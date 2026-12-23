use anyhow::{bail, Context, Result};
use freehand_core::config::{ensure_dir_0700, freehand_home};
use rusqlite::{params, Connection, OptionalExtension};
use serde_json::{Map, Value};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::Duration;

const MAX_VALUE_BYTES: usize = 48_000_000;
const MAX_TOTAL_BYTES: i64 = 96_000_000;

const ALLOWED_TOP_KEYS: &[&str] = &[
    "folded", "next", "theme", "sidebar", "drawer", "codeWrap", "wide", "noside",
];

fn is_allowed_ui_key(key: &str) -> bool {
    !key.is_empty()
        && key.len() <= 200
        && (key.starts_with("freehand.") || ALLOWED_TOP_KEYS.contains(&key))
}

/// Persistent Workbench UI state store backed by `~/.freehand/workbench.sqlite3` (WAL mode, `0600`).
/// Supports per-subkey dictionary merging (e.g. `freehand.drafts`, `freehand.draftImages`,
/// `freehand.draftFiles`, `freehand.seen`) and monotonic `(key, client, seq)` revision guards.
pub struct WorkbenchStateStore {
    path: PathBuf,
    conn: Mutex<Option<Connection>>,
}

impl WorkbenchStateStore {
    pub fn load() -> Self {
        let root = freehand_home();
        let _ = ensure_dir_0700(&root);
        let path = root.join("workbench.sqlite3");
        let conn = Self::connect(&path).ok();
        Self {
            path,
            conn: Mutex::new(conn),
        }
    }

    pub fn open_at(path: PathBuf) -> Result<Self> {
        let conn = Self::connect(&path)?;
        Ok(Self {
            path,
            conn: Mutex::new(Some(conn)),
        })
    }

    fn connect(path: &Path) -> Result<Connection> {
        if let Some(parent) = path.parent() {
            ensure_dir_0700(parent)?;
        }
        let conn = Connection::open(path)
            .with_context(|| format!("failed opening workbench sqlite db {}", path.display()))?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = fs::set_permissions(path, fs::Permissions::from_mode(0o600));
        }
        conn.busy_timeout(Duration::from_secs(10))?;
        let _ = conn.pragma_update(None, "journal_mode", "WAL");
        Self::init_schema(&conn)?;
        Ok(conn)
    }

    fn init_schema(conn: &Connection) -> Result<()> {
        conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS ui (key TEXT PRIMARY KEY, value TEXT NOT NULL);
             CREATE TABLE IF NOT EXISTS revisions (key TEXT, client TEXT, seq INTEGER, PRIMARY KEY (key, client));",
        )?;
        Ok(())
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn snapshot_json(&self) -> Value {
        let mut slot = self.conn.lock().unwrap();
        if slot.is_none() {
            *slot = Self::connect(&self.path).ok();
        }
        let Some(conn) = slot.as_ref() else {
            return Value::Object(Map::new());
        };
        let mut out = Map::new();
        if let Ok(mut stmt) = conn.prepare("SELECT key, value FROM ui ORDER BY key") {
            if let Ok(rows) = stmt.query_map([], |row| {
                Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?))
            }) {
                for pair in rows.flatten() {
                    out.insert(pair.0, Value::String(pair.1));
                }
            }
        }
        Value::Object(out)
    }

    pub fn bootstrap_js(&self) -> String {
        let snap = self.snapshot_json();
        let raw = serde_json::to_string(&snap).unwrap_or_else(|_| "{}".into());
        let safe = raw.replace('<', "\\u003c");
        format!("window.freehandSavedState={safe};\n")
    }

    pub fn apply_changes(
        &self,
        changes: &Map<String, Value>,
        client: Option<&str>,
        seq: Option<i64>,
    ) {
        let _ = self.try_apply_changes(changes, client, seq);
    }

    pub fn try_apply_changes(
        &self,
        changes: &Map<String, Value>,
        client: Option<&str>,
        seq: Option<i64>,
    ) -> Result<()> {
        if changes.len() > 100 {
            bail!("Invalid UI state patch.");
        }
        let client_id = client.unwrap_or("");
        if client_id.len() > 80 {
            bail!("Invalid draft revision.");
        }
        if let Some(s) = seq {
            if s < 0 {
                bail!("Invalid draft revision.");
            }
        }

        // A successful HTTP save acknowledges and removes the desktop recovery copy.
        let mut slot = self.conn.lock().unwrap();
        let conn = match slot.as_mut() {
            Some(conn) => conn,
            None => slot.insert(Self::connect(&self.path)?),
        };
        let tx = conn.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;

        let check_and_record_newer = |rev_key: &str| -> Result<bool> {
            let Some(s) = seq else {
                return Ok(true);
            };
            if client_id.is_empty() {
                return Ok(true);
            }
            let prev: Option<i64> = tx
                .query_row(
                    "SELECT seq FROM revisions WHERE key = ?1 AND client = ?2",
                    params![rev_key, client_id],
                    |r| r.get(0),
                )
                .optional()?;
            if let Some(old_seq) = prev {
                if old_seq >= s {
                    return Ok(false);
                }
            }
            tx.execute(
                "INSERT OR REPLACE INTO revisions (key, client, seq) VALUES (?1, ?2, ?3)",
                params![rev_key, client_id, s],
            )?;
            Ok(true)
        };

        for (key, patch) in changes {
            if !is_allowed_ui_key(key) {
                bail!("Unknown UI state key.");
            }

            match patch {
                Value::Object(submap) => {
                    let existing_raw: Option<String> = tx
                        .query_row("SELECT value FROM ui WHERE key = ?1", params![key], |r| {
                            r.get(0)
                        })
                        .optional()?;
                    let mut merged: Map<String, Value> = existing_raw
                        .as_deref()
                        .and_then(|s| serde_json::from_str::<Value>(s).ok())
                        .and_then(|v| match v {
                            Value::Object(m) => Some(m),
                            _ => None,
                        })
                        .unwrap_or_default();

                    for (sub_k, sub_v) in submap {
                        let composite_rev = format!("{key}\x1f{sub_k}");
                        if !check_and_record_newer(&composite_rev)? {
                            continue;
                        }
                        if sub_v.is_null() {
                            merged.remove(sub_k);
                        } else {
                            merged.insert(sub_k.clone(), sub_v.clone());
                        }
                    }

                    let serialized = serde_json::to_string(&Value::Object(merged))?;
                    if serialized.len() > MAX_VALUE_BYTES {
                        bail!("UI state is too large or invalid.");
                    }
                    tx.execute(
                        "INSERT OR REPLACE INTO ui (key, value) VALUES (?1, ?2)",
                        params![key, serialized],
                    )?;
                }
                Value::Null => {
                    if !check_and_record_newer(key)? {
                        continue;
                    }
                    tx.execute("DELETE FROM ui WHERE key = ?1", params![key])?;
                }
                Value::String(s) => {
                    if !check_and_record_newer(key)? {
                        continue;
                    }
                    if s.len() > MAX_VALUE_BYTES {
                        bail!("UI state is too large or invalid.");
                    }
                    tx.execute(
                        "INSERT OR REPLACE INTO ui (key, value) VALUES (?1, ?2)",
                        params![key, s],
                    )?;
                }
                other => {
                    if !check_and_record_newer(key)? {
                        continue;
                    }
                    let serialized = serde_json::to_string(other)?;
                    if serialized.len() > MAX_VALUE_BYTES {
                        bail!("UI state is too large or invalid.");
                    }
                    tx.execute(
                        "INSERT OR REPLACE INTO ui (key, value) VALUES (?1, ?2)",
                        params![key, serialized],
                    )?;
                }
            }
        }

        let total_bytes: i64 = tx.query_row(
            "SELECT COALESCE(SUM(length(CAST(value AS BLOB))), 0) FROM ui",
            [],
            |r| r.get(0),
        )?;
        if total_bytes > MAX_TOTAL_BYTES {
            bail!("Saved drafts exceed 96 MB. Remove some attachments before saving more.");
        }

        tx.commit()?;
        Ok(())
    }

    pub fn byte_size(&self) -> u64 {
        let base = fs::metadata(&self.path).map(|m| m.len()).unwrap_or(0);
        let wal_path = PathBuf::from(format!("{}-wal", self.path.display()));
        let wal = fs::metadata(wal_path).map(|m| m.len()).unwrap_or(0);
        base + wal
    }
}
