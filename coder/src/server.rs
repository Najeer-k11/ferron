//! The local completion server: a deliberately small HTTP/1.1 server on
//! `std::net`, for one editor on the same machine.
//!
//! Endpoints (JSON in and out):
//!
//! * `GET /health` → `{"ok": true, "model": "…"}`
//! * `POST /complete` with `{"path": "pkg/lib/a.dart", "before": "…",
//!   "max_lines": 1, "max_tokens": 64}` (only `before` is required) →
//!   `{"text": "…", "confidence": -0.31, "tokens": 9, "ms": 41.2}`.
//!   `confidence` is the mean log-probability of the generated tokens.
//!
//! Safety: it listens on 127.0.0.1 only, and rejects requests a web page
//! could make: anything with an `Origin` header (browsers always send one
//! on cross-site POSTs; the VS Code extension host does not) or a `Host`
//! other than localhost (DNS rebinding). One request is served at a time;
//! when several completion requests are waiting (the user kept typing),
//! only the newest is computed and the older ones get an empty answer.

use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::time::{Duration, Instant};

use ferron_tensor::json::{Json, write_string};

use crate::{CompleteOptions, Completion};

/// Largest request body accepted (about 1 MB of code before the cursor).
pub const MAX_BODY: usize = 1 << 20;
/// Largest header section accepted.
const MAX_HEADERS: usize = 16 << 10;
/// The most lines and tokens a request may ask for.
const MAX_LINES: usize = 8;
const MAX_TOKENS: usize = 256;

/// A parsed HTTP request.
#[derive(Debug, Clone, PartialEq)]
pub struct HttpRequest {
    pub method: String,
    pub path: String,
    /// Header names lower-cased.
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
}

impl HttpRequest {
    /// The first header called `name` (lower case).
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k == name)
            .map(|(_, v)| v.as_str())
    }
}

/// Why a request could not be read: an HTTP status and a message.
#[derive(Debug, Clone, PartialEq)]
pub struct HttpError {
    pub status: u16,
    pub message: String,
}

fn bad(status: u16, message: impl Into<String>) -> HttpError {
    HttpError {
        status,
        message: message.into(),
    }
}

/// Reads one request (request line, headers, `Content-Length` body).
pub fn read_request(r: &mut impl BufRead) -> Result<HttpRequest, HttpError> {
    let mut head = Vec::new();
    let mut lines = Vec::new();
    loop {
        let mut line = Vec::new();
        let n = r
            .by_ref()
            .take((MAX_HEADERS + 1 - head.len().min(MAX_HEADERS)) as u64)
            .read_until(b'\n', &mut line)
            .map_err(|e| bad(400, format!("reading the request: {e}")))?;
        if n == 0 {
            return Err(bad(400, "connection closed before the request ended"));
        }
        head.extend_from_slice(&line);
        if head.len() > MAX_HEADERS {
            return Err(bad(431, "request headers too large"));
        }
        let text = String::from_utf8(line).map_err(|_| bad(400, "headers are not UTF-8"))?;
        let text = text.trim_end_matches(['\r', '\n']).to_string();
        if text.is_empty() {
            if lines.is_empty() {
                continue; // tolerate a stray blank line before the request
            }
            break;
        }
        lines.push(text);
    }
    let mut parts = lines[0].split(' ');
    let (Some(method), Some(path), Some(version)) = (parts.next(), parts.next(), parts.next())
    else {
        return Err(bad(400, "malformed request line"));
    };
    if !version.starts_with("HTTP/1.") {
        return Err(bad(505, "only HTTP/1.x is supported"));
    }
    let mut headers = Vec::new();
    for line in &lines[1..] {
        let (k, v) = line
            .split_once(':')
            .ok_or_else(|| bad(400, "malformed header"))?;
        headers.push((k.trim().to_ascii_lowercase(), v.trim().to_string()));
    }
    let mut req = HttpRequest {
        method: method.to_string(),
        path: path.to_string(),
        headers,
        body: Vec::new(),
    };
    if req.header("transfer-encoding").is_some() {
        return Err(bad(411, "send a Content-Length, not chunked encoding"));
    }
    let len = match req.header("content-length") {
        Some(v) => v
            .parse::<usize>()
            .map_err(|_| bad(400, "bad Content-Length"))?,
        None => 0,
    };
    if len > MAX_BODY {
        return Err(bad(413, "request body too large"));
    }
    req.body = vec![0; len];
    r.read_exact(&mut req.body)
        .map_err(|e| bad(400, format!("reading the body: {e}")))?;
    Ok(req)
}

/// Rejects requests that could come from a web page rather than the editor.
pub fn check_origin(req: &HttpRequest) -> Result<(), HttpError> {
    if req.header("origin").is_some() {
        return Err(bad(403, "requests from web pages are not allowed"));
    }
    let host = req.header("host").unwrap_or("");
    let name = match host.strip_prefix('[') {
        Some(v6) => v6.split(']').next().unwrap_or(""),
        None => host.rsplit_once(':').map_or(host, |(h, _)| h),
    };
    if !matches!(name, "127.0.0.1" | "localhost" | "::1") {
        return Err(bad(403, "Host must be localhost"));
    }
    Ok(())
}

/// A completion request.
#[derive(Debug, Clone, PartialEq)]
pub struct CompleteRequest {
    /// File path for the prompt header, e.g. `my_app/lib/main.dart`.
    pub path: String,
    /// The code before the cursor.
    pub before: String,
    pub options: CompleteOptions,
}

/// Parses the JSON body of `POST /complete`.
pub fn parse_complete(body: &[u8]) -> Result<CompleteRequest, HttpError> {
    let json = Json::parse(body).map_err(|e| bad(400, e.to_string()))?;
    let text = |key: &str| -> Result<Option<String>, HttpError> {
        match json.get(key) {
            None | Some(Json::Null) => Ok(None),
            Some(v) => v
                .as_str()
                .map(|s| Some(s.to_string()))
                .ok_or_else(|| bad(400, format!("{key} must be a string"))),
        }
    };
    let count = |key: &str, default: usize, max: usize| -> Result<usize, HttpError> {
        match json.get(key) {
            None | Some(Json::Null) => Ok(default),
            Some(v) => match v.as_u64() {
                Some(n) if (1..=max as u64).contains(&n) => Ok(n as usize),
                _ => Err(bad(
                    400,
                    format!("{key} must be an integer from 1 to {max}"),
                )),
            },
        }
    };
    let defaults = CompleteOptions::default();
    Ok(CompleteRequest {
        path: text("path")?.unwrap_or_else(|| "untitled.dart".into()),
        before: text("before")?.ok_or_else(|| bad(400, "missing \"before\""))?,
        options: CompleteOptions {
            max_lines: count("max_lines", defaults.max_lines, MAX_LINES)?,
            max_tokens: count("max_tokens", defaults.max_tokens, MAX_TOKENS)?,
        },
    })
}

/// The JSON answer to a completion request.
pub fn completion_json(c: &Completion, ms: f64) -> String {
    let mut out = String::from("{\"text\":");
    write_string(&mut out, &c.text);
    let confidence = if c.mean_logprob.is_finite() {
        format!("{:.4}", c.mean_logprob)
    } else {
        "null".into()
    };
    out.push_str(&format!(
        ",\"confidence\":{confidence},\"tokens\":{},\"ms\":{ms:.1}}}",
        c.tokens
    ));
    out
}

fn error_json(message: &str) -> String {
    let mut out = String::from("{\"error\":");
    write_string(&mut out, message);
    out.push('}');
    out
}

/// Writes a JSON response and closes the exchange.
pub fn write_response(w: &mut impl Write, status: u16, body: &str) -> io::Result<()> {
    let reason = match status {
        200 => "OK",
        400 => "Bad Request",
        403 => "Forbidden",
        404 => "Not Found",
        405 => "Method Not Allowed",
        411 => "Length Required",
        413 => "Payload Too Large",
        431 => "Request Header Fields Too Large",
        505 => "HTTP Version Not Supported",
        _ => "Error",
    };
    write!(
        w,
        "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\n\
         Content-Length: {}\r\nConnection: close\r\nCache-Control: no-store\r\n\r\n{body}",
        body.len()
    )?;
    w.flush()
}

/// What to do with one request.
enum Action {
    /// Answer straight away.
    Reply(u16, String),
    /// A completion to compute (unless a newer one arrives first).
    Complete(CompleteRequest),
}

fn route(req: Result<HttpRequest, HttpError>, info: &str) -> Action {
    let req = match req.and_then(|r| check_origin(&r).map(|()| r)) {
        Ok(r) => r,
        Err(e) => return Action::Reply(e.status, error_json(&e.message)),
    };
    match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/health") => {
            let mut body = String::from("{\"ok\":true,\"model\":");
            write_string(&mut body, info);
            body.push('}');
            Action::Reply(200, body)
        }
        ("POST", "/complete") => match parse_complete(&req.body) {
            Ok(c) => Action::Complete(c),
            Err(e) => Action::Reply(e.status, error_json(&e.message)),
        },
        (_, "/health" | "/complete") => Action::Reply(405, error_json("wrong method")),
        _ => Action::Reply(404, error_json("not found")),
    }
}

/// Reads and routes one connection's request.
fn receive(stream: TcpStream, info: &str) -> Option<(TcpStream, Action)> {
    stream.set_nonblocking(false).ok()?;
    stream.set_read_timeout(Some(Duration::from_secs(5))).ok()?;
    stream
        .set_write_timeout(Some(Duration::from_secs(5)))
        .ok()?;
    let mut reader = BufReader::new(stream.try_clone().ok()?);
    let action = route(read_request(&mut reader), info);
    Some((stream, action))
}

/// Serves requests until the process ends. `complete` runs the model;
/// `info` describes it for `/health`. Logs one line per request to
/// stderr when `verbose`.
pub fn serve(
    listener: &TcpListener,
    info: &str,
    verbose: bool,
    mut complete: impl FnMut(&CompleteRequest) -> Completion,
) -> io::Result<()> {
    loop {
        listener.set_nonblocking(false)?;
        let (stream, _) = listener.accept()?;
        let Some(first) = receive(stream, info) else {
            continue;
        };
        // Collect everything else already waiting; only the newest
        // completion is worth computing.
        let mut pending: Option<(TcpStream, CompleteRequest)> = None;
        let mut next = Some(first);
        while let Some((mut stream, action)) = next.take() {
            match action {
                Action::Reply(status, body) => {
                    let _ = write_response(&mut stream, status, &body);
                }
                Action::Complete(req) => {
                    if let Some((mut old, _)) = pending.replace((stream, req)) {
                        let empty = Completion {
                            text: String::new(),
                            mean_logprob: f32::NEG_INFINITY,
                            tokens: 0,
                        };
                        let _ = write_response(&mut old, 200, &completion_json(&empty, 0.0));
                    }
                }
            }
            listener.set_nonblocking(true)?;
            next = match listener.accept() {
                Ok((s, _)) => receive(s, info),
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => None,
                Err(e) => return Err(e),
            };
        }
        if let Some((mut stream, req)) = pending {
            let t0 = Instant::now();
            let c = complete(&req);
            let ms = t0.elapsed().as_secs_f64() * 1e3;
            if verbose {
                eprintln!(
                    "{:>6.1} ms  {:>3} tokens  {:<40} {:?}",
                    ms,
                    c.tokens,
                    req.path,
                    c.text.chars().take(60).collect::<String>()
                );
            }
            let _ = write_response(&mut stream, 200, &completion_json(&c, ms));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(raw: &str) -> Result<HttpRequest, HttpError> {
        read_request(&mut raw.as_bytes())
    }

    #[test]
    fn reads_a_post_with_a_body() {
        let body = r#"{"before":"void main() {"}"#;
        let raw = format!(
            "POST /complete HTTP/1.1\r\nHost: 127.0.0.1:8737\r\nContent-Type: application/json\r\n\
             Content-Length: {}\r\n\r\n{body}",
            body.len()
        );
        let req = parse(&raw).unwrap();
        assert_eq!(
            (req.method.as_str(), req.path.as_str()),
            ("POST", "/complete")
        );
        assert_eq!(req.header("content-type"), Some("application/json"));
        assert_eq!(req.body, body.as_bytes());
        assert!(check_origin(&req).is_ok());
        let c = parse_complete(&req.body).unwrap();
        assert_eq!(c.before, "void main() {");
        assert_eq!(c.path, "untitled.dart");
        assert_eq!(c.options.max_lines, 1);
    }

    #[test]
    fn rejects_bad_requests() {
        assert_eq!(parse("GET / HTTP/2\r\n\r\n").unwrap_err().status, 505);
        assert_eq!(parse("GET /\r\n\r\n").unwrap_err().status, 400);
        assert_eq!(
            parse("POST /complete HTTP/1.1\r\nContent-Length: 99999999\r\n\r\n")
                .unwrap_err()
                .status,
            413
        );
        assert_eq!(
            parse("POST /complete HTTP/1.1\r\nContent-Length: 10\r\n\r\nshort")
                .unwrap_err()
                .status,
            400
        );
        let huge = format!("GET / HTTP/1.1\r\nX: {}\r\n\r\n", "a".repeat(MAX_HEADERS));
        assert_eq!(parse(&huge).unwrap_err().status, 431);
    }

    #[test]
    fn only_local_editors_are_allowed() {
        let with =
            |headers: &str| parse(&format!("GET /health HTTP/1.1\r\n{headers}\r\n")).unwrap();
        for ok in [
            "Host: 127.0.0.1:8737\r\n",
            "Host: localhost\r\n",
            "Host: [::1]:8737\r\n",
        ] {
            assert!(check_origin(&with(ok)).is_ok(), "{ok}");
        }
        for no in [
            "",
            "Host: evil.example:8737\r\n",
            "Host: 127.0.0.1:8737\r\nOrigin: https://evil.example\r\n",
        ] {
            assert_eq!(check_origin(&with(no)).unwrap_err().status, 403, "{no}");
        }
    }

    #[test]
    fn completion_requests_are_validated() {
        let c =
            parse_complete(br#"{"path":"a/b.dart","before":"x","max_lines":3,"max_tokens":20}"#)
                .unwrap();
        assert_eq!(
            (c.path.as_str(), c.options.max_lines, c.options.max_tokens),
            ("a/b.dart", 3, 20)
        );
        for bad_body in [
            &br#"{"path":"a.dart"}"#[..],
            br#"{"before":1}"#,
            br#"{"before":"x","max_lines":0}"#,
            br#"{"before":"x","max_tokens":100000}"#,
            br#"not json"#,
        ] {
            assert_eq!(parse_complete(bad_body).unwrap_err().status, 400);
        }
    }

    #[test]
    fn answers_are_json() {
        let c = Completion {
            text: "setState(() {\"x\"});\n".into(),
            mean_logprob: -0.25,
            tokens: 7,
        };
        let json = completion_json(&c, 12.34);
        let v = Json::parse(json.as_bytes()).unwrap();
        assert_eq!(
            v.get("text").unwrap().as_str(),
            Some("setState(() {\"x\"});\n")
        );
        assert_eq!(v.get("tokens").unwrap().as_u64(), Some(7));
        let none = Completion {
            text: String::new(),
            mean_logprob: f32::NEG_INFINITY,
            tokens: 0,
        };
        assert_eq!(
            Json::parse(completion_json(&none, 0.0).as_bytes())
                .unwrap()
                .get("confidence"),
            Some(&Json::Null)
        );
    }

    #[test]
    fn serves_over_tcp() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        std::thread::spawn(move || {
            let _ = serve(&listener, "test model", false, |req| Completion {
                text: format!("<{}>", req.before),
                mean_logprob: -0.5,
                tokens: 1,
            });
        });
        let send = |raw: String| {
            let mut s = TcpStream::connect(addr).unwrap();
            s.write_all(raw.as_bytes()).unwrap();
            s
        };
        let answer = |mut s: TcpStream| {
            let mut out = String::new();
            s.read_to_string(&mut out).unwrap();
            let (head, body) = out.split_once("\r\n\r\n").unwrap();
            (head.lines().next().unwrap().to_string(), body.to_string())
        };
        let post = |before: &str| {
            let body = format!("{{\"before\":\"{before}\"}}");
            format!(
                "POST /complete HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{body}",
                body.len()
            )
        };
        let (status, body) = answer(send(
            "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n".into(),
        ));
        assert_eq!(status, "HTTP/1.1 200 OK");
        assert!(body.contains("test model"));
        let (_, body) = answer(send(post("abc")));
        assert_eq!(
            Json::parse(body.as_bytes())
                .unwrap()
                .get("text")
                .unwrap()
                .as_str(),
            Some("<abc>")
        );
        let (status, _) = answer(send("GET /nope HTTP/1.1\r\nHost: localhost\r\n\r\n".into()));
        assert!(status.contains("404"));
    }
}
