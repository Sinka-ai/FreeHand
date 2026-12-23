use anyhow::{anyhow, bail, Result};
use freehand_core::session::now_unix;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const MAX_TERMINALS: usize = 12;
const MAX_SCROLLBACK_BYTES: usize = 1_000_000;
const MAX_INPUT_BYTES: usize = 65_536;

struct ScrollbackState {
    output: String,
    offset: usize,
    utf8_rem: Vec<u8>,
}

impl ScrollbackState {
    fn new() -> Self {
        Self {
            output: String::new(),
            offset: 0,
            utf8_rem: Vec::with_capacity(4),
        }
    }

    fn push_bytes(&mut self, bytes: &[u8]) {
        self.utf8_rem.extend_from_slice(bytes);
        loop {
            match std::str::from_utf8(&self.utf8_rem) {
                Ok(valid) => {
                    self.output.push_str(valid);
                    self.utf8_rem.clear();
                    break;
                }
                Err(err) => {
                    let valid_up_to = err.valid_up_to();
                    if valid_up_to > 0 {
                        let valid_str =
                            unsafe { std::str::from_utf8_unchecked(&self.utf8_rem[..valid_up_to]) };
                        self.output.push_str(valid_str);
                        self.utf8_rem.drain(..valid_up_to);
                    }
                    match err.error_len() {
                        Some(bad_len) => {
                            self.output.push('\u{FFFD}');
                            self.utf8_rem.drain(..bad_len);
                        }
                        None => {
                            // Incomplete trailing multi-byte UTF-8 sequence; wait for next read.
                            break;
                        }
                    }
                }
            }
        }

        if self.output.len() > MAX_SCROLLBACK_BYTES {
            let target_drop = self.output.len() - MAX_SCROLLBACK_BYTES;
            let mut cut = target_drop;
            while cut < self.output.len() && !self.output.is_char_boundary(cut) {
                cut += 1;
            }
            self.output.drain(..cut);
            self.offset += cut;
        }
    }

    fn flush_eof(&mut self) {
        if !self.utf8_rem.is_empty() {
            self.output
                .push_str(&String::from_utf8_lossy(&self.utf8_rem));
            self.utf8_rem.clear();
        }
    }

    fn read_after(&self, after: usize) -> (String, bool, usize) {
        let cursor = self.offset + self.output.len();
        if after < self.offset {
            (self.output.clone(), true, cursor)
        } else if after >= cursor {
            (String::new(), false, cursor)
        } else {
            let mut rel = after - self.offset;
            while rel < self.output.len() && !self.output.is_char_boundary(rel) {
                rel += 1;
            }
            (self.output[rel..].to_string(), false, cursor)
        }
    }
}

struct ManagedTerminal {
    id: String,
    owner: String,
    cwd: String,
    name: String,
    started: f64,
    pid: u32,
    rows_cols: Mutex<(u16, u16)>,
    scrollback: Arc<Mutex<ScrollbackState>>,
    exit_code: Arc<Mutex<Option<i32>>>,
    #[cfg(unix)]
    master_fd: Mutex<Option<libc::c_int>>,
    child: Arc<Mutex<Option<Child>>>,
}

#[cfg(unix)]
impl Drop for ManagedTerminal {
    fn drop(&mut self) {
        if let Some(fd) = self.master_fd.lock().unwrap().take() {
            unsafe {
                libc::close(fd);
            }
        }
    }
}

#[derive(Default)]
pub struct TerminalHub {
    terms: Mutex<HashMap<String, Arc<ManagedTerminal>>>,
}

impl TerminalHub {
    pub fn count(&self) -> usize {
        self.terms.lock().unwrap().len()
    }

    pub fn any_running(&self) -> bool {
        let map = self.terms.lock().unwrap();
        map.values().any(|t| {
            Self::poll_exit(t);
            t.exit_code.lock().unwrap().is_none()
        })
    }

    pub fn has_running_for_owner(&self, owner: &str) -> bool {
        let map = self.terms.lock().unwrap();
        map.values().any(|t| {
            if t.owner != owner {
                return false;
            }
            Self::poll_exit(t);
            t.exit_code.lock().unwrap().is_none()
        })
    }

    fn poll_exit(term: &ManagedTerminal) {
        if term.exit_code.lock().unwrap().is_some() {
            return;
        }
        let mut cg = term.child.lock().unwrap();
        if let Some(ref mut ch) = *cg {
            if let Ok(Some(status)) = ch.try_wait() {
                let code = status_to_exit_code(status);
                *term.exit_code.lock().unwrap() = Some(code);
                *cg = None;
            }
        }
    }

    #[cfg(unix)]
    pub async fn start(
        &self,
        owner: &str,
        cwd: &Path,
        name: Option<&str>,
        initial_cmd: Option<&str>,
    ) -> Result<Value> {
        use std::os::fd::FromRawFd;
        use std::os::unix::process::CommandExt;

        if self.count() >= MAX_TERMINALS {
            bail!("Close a terminal before opening another (maximum {MAX_TERMINALS}).");
        }
        if let Some(cmd) = initial_cmd {
            if cmd.len() > 4000 {
                bail!("A script is one command line of up to 4000 characters.");
            }
        }

        let id = uuid::Uuid::new_v4().simple().to_string();
        let initial_rows: u16 = 24;
        let initial_cols: u16 = 80;

        let mut master_fd: libc::c_int = -1;
        let mut slave_fd: libc::c_int = -1;
        let rc = unsafe {
            libc::openpty(
                &mut master_fd,
                &mut slave_fd,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            )
        };
        if rc != 0 {
            return Err(std::io::Error::last_os_error().into());
        }

        // Prevent master_fd from leaking into child across exec
        unsafe {
            libc::fcntl(master_fd, libc::F_SETFD, libc::FD_CLOEXEC);
        }

        // Set initial 24x80 window size via ioctl(TIOCSWINSZ)
        let ws = libc::winsize {
            ws_row: initial_rows,
            ws_col: initial_cols,
            ws_xpixel: 0,
            ws_ypixel: 0,
        };
        #[allow(clippy::useless_conversion)]
        unsafe {
            libc::ioctl(master_fd, libc::TIOCSWINSZ as _, &ws);
        }

        let dup_slave = |sfd: libc::c_int| -> Result<std::fs::File> {
            let d = unsafe { libc::dup(sfd) };
            if d < 0 {
                Err(std::io::Error::last_os_error().into())
            } else {
                Ok(unsafe { std::fs::File::from_raw_fd(d) })
            }
        };

        let spawn_result = (|| -> Result<(Child, libc::c_int)> {
            let stdin_f = dup_slave(slave_fd)?;
            let stdout_f = dup_slave(slave_fd)?;
            let stderr_f = dup_slave(slave_fd)?;

            let reader_fd = unsafe { libc::dup(master_fd) };
            if reader_fd < 0 {
                return Err(std::io::Error::last_os_error().into());
            }
            unsafe {
                libc::fcntl(reader_fd, libc::F_SETFD, libc::FD_CLOEXEC);
            }

            let shell = std::env::var("SHELL")
                .ok()
                .filter(|s| !s.trim().is_empty() && Path::new(s).is_file())
                .unwrap_or_else(|| "/bin/bash".into());

            let mut cmd = Command::new(&shell);
            cmd.arg("-i")
                .current_dir(cwd)
                .env("TERM", "xterm-256color")
                .env("COLORTERM", "truecolor")
                .stdin(Stdio::from(stdin_f))
                .stdout(Stdio::from(stdout_f))
                .stderr(Stdio::from(stderr_f));

            unsafe {
                cmd.pre_exec(|| {
                    if libc::setsid() == -1 {
                        return Err(std::io::Error::last_os_error());
                    }
                    #[allow(clippy::useless_conversion)]
                    if libc::ioctl(0, libc::TIOCSCTTY as _, 0 as libc::c_int) == -1 {
                        return Err(std::io::Error::last_os_error());
                    }
                    Ok(())
                });
            }

            match cmd.spawn() {
                Ok(child) => Ok((child, reader_fd)),
                Err(e) => {
                    unsafe {
                        libc::close(reader_fd);
                    }
                    Err(e.into())
                }
            }
        })();

        // Always close the parent's slave_fd so EOF is delivered cleanly when child exits
        unsafe {
            libc::close(slave_fd);
        }

        let (child, reader_fd) = match spawn_result {
            Ok(pair) => pair,
            Err(err) => {
                unsafe {
                    libc::close(master_fd);
                }
                return Err(err);
            }
        };

        // Set non-blocking on master_fd for timed non-blocking writes
        unsafe {
            let flags = libc::fcntl(master_fd, libc::F_GETFL);
            if flags >= 0 {
                libc::fcntl(master_fd, libc::F_SETFL, flags | libc::O_NONBLOCK);
            }
        }

        let pid = child.id();
        let scrollback = Arc::new(Mutex::new(ScrollbackState::new()));
        let exit_code = Arc::new(Mutex::new(None));
        let child_arc = Arc::new(Mutex::new(Some(child)));

        let sb_reader = Arc::clone(&scrollback);
        let child_reader = Arc::clone(&child_arc);
        let exit_reader = Arc::clone(&exit_code);
        std::thread::Builder::new()
            .name(format!("freehand-pty-{}", &id[..8]))
            .spawn(move || {
                let mut buf = [0u8; 16_384];
                loop {
                    let n = unsafe {
                        libc::read(
                            reader_fd,
                            buf.as_mut_ptr() as *mut libc::c_void,
                            buf.len(),
                        )
                    };
                    if n > 0 {
                        sb_reader.lock().unwrap().push_bytes(&buf[..n as usize]);
                    } else if n == 0 {
                        break;
                    } else {
                        let err = std::io::Error::last_os_error();
                        if err.raw_os_error() == Some(libc::EINTR) {
                            continue;
                        }
                        if err.raw_os_error() == Some(libc::EAGAIN) {
                            std::thread::sleep(Duration::from_millis(10));
                            continue;
                        }
                        // EIO on Linux or EBADF when closed
                        break;
                    }
                }
                sb_reader.lock().unwrap().flush_eof();
                unsafe {
                    libc::close(reader_fd);
                }
                let mut cg = child_reader.lock().unwrap();
                if let Some(mut ch) = cg.take() {
                    if let Ok(st) = ch.wait() {
                        *exit_reader.lock().unwrap() = Some(status_to_exit_code(st));
                    }
                }
            })?;

        let clean_name = name
            .map(|n| n.chars().take(60).collect::<String>())
            .unwrap_or_default();

        let term = Arc::new(ManagedTerminal {
            id: id.clone(),
            owner: owner.to_string(),
            cwd: cwd.to_string_lossy().to_string(),
            name: clean_name,
            started: now_unix(),
            pid,
            rows_cols: Mutex::new((initial_rows, initial_cols)),
            scrollback,
            exit_code,
            master_fd: Mutex::new(Some(master_fd)),
            child: child_arc,
        });

        self.terms
            .lock()
            .unwrap()
            .insert(id.clone(), Arc::clone(&term));

        if let Some(cmd_text) = initial_cmd {
            let trimmed = cmd_text.trim();
            if !trimmed.is_empty() {
                let _ = self.write_input(&id, &format!("{trimmed}\r")).await;
            }
        }

        Ok(Self::snapshot(&term, 0))
    }

    pub async fn write_input(&self, id: &str, text: &str) -> Result<()> {
        let term = self
            .terms
            .lock()
            .unwrap()
            .get(id)
            .cloned()
            .ok_or_else(|| anyhow!("No such terminal in this session."))?;

        Self::poll_exit(&term);
        if term.exit_code.lock().unwrap().is_some() {
            bail!("This terminal has exited. Start a new terminal.");
        }

        let data = text.as_bytes();
        if data.len() > MAX_INPUT_BYTES {
            bail!("Terminal input is limited to 64 KB.");
        }
        if data.is_empty() {
            return Ok(());
        }

        #[cfg(unix)]
        {
            let payload = data.to_vec();
            tokio::task::spawn_blocking(move || -> Result<()> {
                let deadline = Instant::now() + Duration::from_secs(2);
                let mut written = 0usize;
                while written < payload.len() {
                    if Instant::now() >= deadline {
                        bail!(
                            "Terminal input is blocked; only part of the paste may have been accepted."
                        );
                    }
                    let fd_opt = *term.master_fd.lock().unwrap();
                    let Some(fd) = fd_opt else {
                        bail!("This terminal has closed.");
                    };
                    let n = unsafe {
                        libc::write(
                            fd,
                            payload[written..].as_ptr() as *const libc::c_void,
                            payload.len() - written,
                        )
                    };
                    if n > 0 {
                        written += n as usize;
                    } else {
                        let err = std::io::Error::last_os_error();
                        match err.raw_os_error() {
                            Some(libc::EINTR) => continue,
                            Some(e) if e == libc::EAGAIN || e == libc::EWOULDBLOCK => {
                                std::thread::sleep(Duration::from_millis(10));
                            }
                            _ => bail!("This terminal has closed."),
                        }
                    }
                }
                Ok(())
            })
            .await??;
        }
        Ok(())
    }

    pub fn resize(&self, id: &str, rows: u16, cols: u16) -> Result<(u16, u16)> {
        let term = self
            .terms
            .lock()
            .unwrap()
            .get(id)
            .cloned()
            .ok_or_else(|| anyhow!("No such terminal in this session."))?;

        let clamped_rows = rows.clamp(2, 200);
        let clamped_cols = cols.clamp(10, 500);
        *term.rows_cols.lock().unwrap() = (clamped_rows, clamped_cols);

        Self::poll_exit(&term);
        if term.exit_code.lock().unwrap().is_some() {
            return Ok((clamped_rows, clamped_cols));
        }

        #[cfg(unix)]
        {
            if let Some(fd) = *term.master_fd.lock().unwrap() {
                let ws = libc::winsize {
                    ws_row: clamped_rows,
                    ws_col: clamped_cols,
                    ws_xpixel: 0,
                    ws_ypixel: 0,
                };
                #[allow(clippy::useless_conversion)]
                let rc = unsafe { libc::ioctl(fd, libc::TIOCSWINSZ as _, &ws) };
                if rc != 0 {
                    return Err(std::io::Error::last_os_error().into());
                }
                unsafe {
                    libc::killpg(term.pid as libc::pid_t, libc::SIGWINCH);
                }
            }
        }
        Ok((clamped_rows, clamped_cols))
    }

    pub fn dimensions(&self, id: &str) -> Option<(u16, u16)> {
        self.terms
            .lock()
            .unwrap()
            .get(id)
            .map(|t| *t.rows_cols.lock().unwrap())
    }

    pub fn exists_for_owner(&self, id: &str, owner: &str) -> bool {
        self.terms
            .lock()
            .unwrap()
            .get(id)
            .map(|t| t.owner == owner)
            .unwrap_or(false)
    }

    pub async fn close(&self, id: &str) {
        let removed = self.terms.lock().unwrap().remove(id);
        let Some(term) = removed else {
            return;
        };
        tokio::task::spawn_blocking(move || {
            Self::terminate_sync(&term);
        })
        .await
        .ok();
    }

    pub fn close_all_sync(&self) {
        let drained: Vec<Arc<ManagedTerminal>> = self
            .terms
            .lock()
            .unwrap()
            .drain()
            .map(|(_, v)| v)
            .collect();
        for term in drained {
            Self::terminate_sync(&term);
        }
    }

    fn terminate_sync(term: &ManagedTerminal) {
        #[cfg(unix)]
        {
            if let Some(fd) = term.master_fd.lock().unwrap().take() {
                unsafe {
                    libc::close(fd);
                }
            }
            if term.exit_code.lock().unwrap().is_none() {
                unsafe {
                    libc::killpg(term.pid as libc::pid_t, libc::SIGHUP);
                }
                let deadline = Instant::now() + Duration::from_millis(600);
                loop {
                    Self::poll_exit(term);
                    if term.exit_code.lock().unwrap().is_some() || Instant::now() >= deadline {
                        break;
                    }
                    std::thread::sleep(Duration::from_millis(25));
                }
                if term.exit_code.lock().unwrap().is_none() {
                    unsafe {
                        libc::killpg(term.pid as libc::pid_t, libc::SIGKILL);
                    }
                    if let Some(mut ch) = term.child.lock().unwrap().take() {
                        let _ = ch.kill();
                        if let Ok(st) = ch.wait() {
                            *term.exit_code.lock().unwrap() = Some(status_to_exit_code(st));
                        }
                    }
                }
            }
        }
    }

    pub fn list_for_session(&self, owner: &str, only_id: Option<&str>, after: usize) -> Vec<Value> {
        let map = self.terms.lock().unwrap();
        let mut items = Vec::new();
        for t in map.values() {
            if t.owner != owner {
                continue;
            }
            if let Some(fid) = only_id {
                if !fid.is_empty() && t.id != fid {
                    continue;
                }
            }
            items.push(Self::snapshot(t, after));
        }
        items.sort_by(|a, b| {
            let sa = a.get("started").and_then(|v| v.as_f64()).unwrap_or(0.0);
            let sb = b.get("started").and_then(|v| v.as_f64()).unwrap_or(0.0);
            sa.partial_cmp(&sb).unwrap_or(std::cmp::Ordering::Equal)
        });
        items
    }

    fn snapshot(t: &ManagedTerminal, after: usize) -> Value {
        Self::poll_exit(t);
        let (output, reset, cursor) = t.scrollback.lock().unwrap().read_after(after);
        let exit = *t.exit_code.lock().unwrap();
        json!({
            "id": t.id,
            "cwd": t.cwd,
            "owner": t.owner,
            "started": t.started,
            "name": t.name,
            "output": output,
            "reset": reset,
            "cursor": cursor,
            "exit": exit,
        })
    }
}

fn status_to_exit_code(status: std::process::ExitStatus) -> i32 {
    if let Some(code) = status.code() {
        return code;
    }
    #[cfg(unix)]
    {
        use std::os::unix::process::ExitStatusExt;
        if let Some(sig) = status.signal() {
            return -sig;
        }
    }
    -1
}
