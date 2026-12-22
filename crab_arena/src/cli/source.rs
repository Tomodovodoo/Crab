//! Where a position or a game comes from: a CGP, a GCG file, standard input,
//! or a game's address on woogles.io.
//!
//! Woogles documents its API (api/buf.md in woogles-io/liwords): a game's GCG
//! is one POST to `GameMetadataService/GetGCG`, without a login. Crab asks for
//! one game at a time, says who it is, and keeps the answer. cross-tables.com
//! documents no such way in, so its games are downloaded by hand from the
//! "Download .gcg" link on their page.
use super::position::read_gcg;
use anyhow::{Context, Result, anyhow, bail, ensure};
use std::{
    io::{Read, Write},
    path::{Path, PathBuf},
    process::{Command, Stdio},
    time::Duration,
};

const WOOGLES: &str = "https://woogles.io/api/game_service.GameMetadataService/GetGCG";
/// A GCG is a few kB; anything near this is not one.
const MOST_BYTES: usize = 1 << 20;
/// A game that was not over when it was fetched may have gone on: its copy is
/// used for this long.
const UNFINISHED: Duration = Duration::from_secs(3600);

/// A game's GCG and what to call it.
#[derive(Clone, Debug)]
pub struct Game {
    pub text: String,
    pub name: String,
}

/// What a command was given to look at.
#[derive(Clone, Debug)]
pub enum Place {
    Cgp(String),
    Game(Game),
}

/// A CGP starts with its board: fifteen rows.
pub fn is_cgp(text: &str) -> bool {
    text.split_whitespace().next().is_some_and(|b| b.matches('/').count() == 14 && !b.contains(':'))
}

/// A CGP, or whatever `game` reads. `-` is standard input; a file or standard
/// input may hold either.
pub fn open(what: &str) -> Result<Place> {
    let what = what.trim();
    ensure!(!what.is_empty(), "usage no position: give a CGP in quotes, a GCG file or a woogles.io address");
    if is_cgp(what) {
        return Ok(Place::Cgp(what.to_string()));
    }
    let game = game(what)?;
    Ok(if is_cgp(&game.text) { Place::Cgp(game.text.trim().to_string()) } else { Place::Game(game) })
}

/// `game`'s GCG text alone.
pub fn read(what: &str) -> Result<String> {
    Ok(game(what)?.text)
}

/// A game from a GCG file, standard input (`-`), a woogles.io address, or
/// `woogles ID`.
pub fn game(what: &str) -> Result<Game> {
    let what = what.trim().trim_matches('"');
    if what == "-" {
        let mut bytes = Vec::new();
        std::io::stdin().lock().read_to_end(&mut bytes).context("bad-position standard input")?;
        return Ok(Game { text: String::from_utf8_lossy(&bytes).into_owned(), name: "standard input".into() });
    }
    let path = Path::new(what);
    if path.is_file() {
        let name = path.file_name().map_or_else(|| what.to_string(), |n| n.to_string_lossy().into_owned());
        return Ok(Game { text: read_gcg(what)?.trim_start_matches('\u{feff}').to_string(), name });
    }
    match address(what)? {
        Some(id) => woogles(&id),
        None => bail!("bad-position there is no file {what}: give a CGP in quotes, a GCG file or a woogles.io address"),
    }
}

/// The Woogles game an address or `woogles ID` names. `None`: not an address.
/// An address Crab does not fetch from says what to do instead.
fn address(what: &str) -> Result<Option<String>> {
    let lower = what.to_ascii_lowercase();
    for site in ["xt ", "cross-tables ", "crosstables "] {
        if let Some(n) = lower.strip_prefix(site) {
            return Err(by_hand(&format!("https://www.cross-tables.com/annotated/{}", n.trim())));
        }
    }
    if let Some(id) = lower.strip_prefix("woogles ").map(|_| what["woogles ".len()..].trim()) {
        return woogles_id(id).map(Some);
    }
    let bare = lower.strip_prefix("https://").or_else(|| lower.strip_prefix("http://")).unwrap_or(&lower);
    let bare = bare.strip_prefix("www.").unwrap_or(bare);
    let host = bare.split(['/', '?', '#']).next().unwrap_or("");
    if host == "cross-tables.com" || host.ends_with(".cross-tables.com") {
        return Err(by_hand(what));
    }
    if host == "woogles.io" {
        // The path keeps its case: IDs tell upper from lower.
        let path = &what[what.len() - bare.len() + host.len()..];
        let path = path.split(['?', '#']).next().unwrap_or("");
        let mut parts = path.split('/').filter(|p| !p.is_empty());
        return match (parts.next(), parts.next()) {
            (Some("game" | "anno" | "editor" | "embed"), Some(id)) => woogles_id(id).map(Some),
            _ => bail!("bad-position {what} is not a game: a game's address looks like https://woogles.io/game/ABC123"),
        };
    }
    if lower.starts_with("https://") || lower.starts_with("http://") {
        bail!("bad-position Crab loads games from woogles.io only. Download the GCG file from {what} and give Crab the file");
    }
    Ok(None)
}

fn by_hand(page: &str) -> anyhow::Error {
    anyhow!("bad-position Crab does not load games from cross-tables.com itself. Open {page}, click \"Download .gcg\", and give Crab that file")
}

fn woogles_id(id: &str) -> Result<String> {
    ensure!(
        (4..=64).contains(&id.len()) && id.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_'),
        "bad-position {id} is not a Woogles game: use the letters and digits after /game/ in its address"
    );
    Ok(id.to_string())
}

/// Where fetched games are kept.
fn kept() -> Option<PathBuf> {
    let env = |k: &str| std::env::var_os(k).filter(|v| !v.is_empty()).map(PathBuf::from);
    let base = if cfg!(windows) {
        env("LOCALAPPDATA")
    } else if cfg!(target_os = "macos") {
        env("HOME").map(|h| h.join("Library/Application Support"))
    } else {
        env("XDG_DATA_HOME").or_else(|| env("HOME").map(|h| h.join(".local/share")))
    };
    base.map(|b| b.join("crab").join("games"))
}

/// The game ended: a GCG closes with the points for the tiles left on a rack,
/// written in parentheses.
fn finished(gcg: &str) -> bool {
    gcg.lines().rev().map(str::trim).filter(|l| l.starts_with('>')).take(4).any(|l| {
        l.split_once(':').is_some_and(|(_, rest)| {
            rest.split_whitespace().take(2).any(|f| f.starts_with('(') && f.trim_matches(['(', ')']).bytes().all(|b| b.is_ascii_uppercase() || b == b'?'))
        })
    })
}

fn woogles(id: &str) -> Result<Game> {
    let name = format!("woogles.io/game/{id}");
    let copy = kept().map(|d| d.join(format!("woogles-{id}.gcg")));
    if let Some(copy) = &copy
        && let Ok(text) = std::fs::read_to_string(copy)
    {
        let fresh = std::fs::metadata(copy).and_then(|m| m.modified()).ok().and_then(|t| t.elapsed().ok()).is_some_and(|age| age < UNFINISHED);
        if finished(&text) || fresh {
            return Ok(Game { text, name });
        }
    }
    let offline = std::env::var("CRAB_OFFLINE").is_ok_and(|v| !v.is_empty() && v != "0");
    ensure!(!offline, "x-crab-offline {name} is not on this computer yet, and CRAB_OFFLINE is set");
    eprintln!("crab: loading {name}");
    let (status, body) = post(WOOGLES, &serde_json::json!({ "game_id": id }).to_string())
        .map_err(|e| anyhow!("x-crab-no-network {name} could not be loaded: {e:#}"))?;
    let answer: serde_json::Value = serde_json::from_str(&body).unwrap_or_default();
    let text = match answer["gcg"].as_str() {
        Some(gcg) if status == 200 && gcg.contains('>') => gcg.replace("\r\n", "\n"),
        _ => {
            let why = answer["message"].as_str().map_or_else(|| format!("the site answered with status {status}"), |m| m.chars().filter(|c| !c.is_control()).take(200).collect());
            bail!("bad-position Woogles has no finished game {id} to give: {why}");
        }
    };
    if let Some(copy) = &copy
        && let Some(dir) = copy.parent()
    {
        // Whole or not at all: another Crab may be reading it.
        let part = dir.join(format!("woogles-{id}.{}.part", std::process::id()));
        let _ = std::fs::create_dir_all(dir).and_then(|()| std::fs::write(&part, &text)).and_then(|()| std::fs::rename(&part, copy));
        let _ = std::fs::remove_file(&part);
    }
    Ok(Game { text, name })
}

/// POST `body` (JSON) to `url` with the first tool the system has, as the
/// downloads do: curl, else PowerShell on Windows and wget elsewhere. The
/// status and the answer.
fn post(url: &str, body: &str) -> Result<(u16, String)> {
    let agent = format!("crab/{}", super::VERSION);
    let mut curl = Command::new("curl");
    curl.args(["-sS", "--proto", "=https", "--connect-timeout", "15", "--max-time", "60", "-A", &agent])
        .args(["-H", "Content-Type: application/json", "--data-binary", "@-", "-w", "\n%{http_code}"])
        .arg(url);
    let other = if cfg!(windows) {
        let mut ps = Command::new("powershell");
        ps.args([
            "-NoProfile", "-NonInteractive", "-Command",
            "$ProgressPreference='SilentlyContinue'; [Console]::OutputEncoding=[Text.Encoding]::UTF8; \
             $r=Invoke-WebRequest -UseBasicParsing -Method Post -TimeoutSec 60 -UserAgent $env:CRAB_AGENT -ContentType 'application/json' -Body $env:CRAB_BODY -Uri $env:CRAB_URL; \
             $r.Content; $r.StatusCode",
        ])
        .env("CRAB_AGENT", &agent).env("CRAB_BODY", body).env("CRAB_URL", url);
        ("powershell", ps)
    } else {
        let mut wget = Command::new("wget");
        wget.args(["-q", "-O", "-", "--https-only", "--tries=1", "--timeout=60"])
            .arg(format!("--user-agent={agent}"))
            .arg("--header=Content-Type: application/json")
            .arg(format!("--post-data={body}"))
            .arg(url);
        ("wget", wget)
    };
    for (tool, mut cmd) in [("curl", curl), other] {
        let mut child = match cmd.stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn() {
            Ok(c) => c,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
            Err(e) => bail!("{tool} could not start: {e}"),
        };
        if let Some(mut pipe) = child.stdin.take() {
            let _ = pipe.write_all(body.as_bytes());
        }
        let out = child.wait_with_output()?;
        ensure!(out.stdout.len() <= MOST_BYTES, "the answer is too long to be a game");
        if !out.status.success() {
            let text = String::from_utf8_lossy(&out.stderr);
            let line = text.lines().map(str::trim).find(|l| !l.is_empty()).unwrap_or("no message");
            bail!("{}", line.chars().filter(|c| !c.is_control()).take(200).collect::<String>());
        }
        let text = String::from_utf8_lossy(&out.stdout).into_owned();
        // wget says nothing of the status, but fails on any that is not 200.
        if tool == "wget" {
            return Ok((200, text));
        }
        let (answer, status) = text.trim_end().rsplit_once('\n').context("no answer")?;
        return Ok((status.trim().parse().unwrap_or(0), answer.to_string()));
    }
    bail!("neither curl nor {} is installed", if cfg!(windows) { "PowerShell" } else { "wget" })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn addresses_name_one_game_or_say_what_to_do() {
        for a in [
            "https://woogles.io/game/XuoAntzD", "http://www.woogles.io/game/XuoAntzD?turn=3", "woogles.io/anno/XuoAntzD/", "woogles XuoAntzD",
        ] {
            assert_eq!(address(a).unwrap().as_deref(), Some("XuoAntzD"), "{a}");
        }
        assert_eq!(address("game.gcg").unwrap(), None);
        for a in ["https://woogles.io/", "woogles ../../x", "https://woogles.io/game/a%2Fb", "https://example.com/a.gcg"] {
            assert!(address(a).is_err(), "{a}");
        }
        for a in ["https://www.cross-tables.com/annotated/61593", "xt 61593"] {
            let e = address(a).unwrap_err().to_string();
            assert!(e.contains("cross-tables.com/annotated/61593") && e.contains("Download .gcg"), "{e}");
        }
        assert!(finished(">a: AB C1 AB +8 100\n>b: (XY) +24 200\n"));
        assert!(finished(">a: XY (XY) -12 88\n"));
        assert!(!finished(">a: AB C1 AB +8 100\n>b: XYZ (challenge) +5 200\n"));
    }
}
