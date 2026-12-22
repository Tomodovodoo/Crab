//! MacondoZig SIU 0.3. Keep the public last play for the elite bot's read.
use super::*;
use crab_core::referee::{Board, PublicMove};

fn last_move(board: &Board, play: &PublicMove) -> String {
    let tiles = match play {
        PublicMove::Pass => return "pass".into(),
        PublicMove::Exchange(n) => return format!("ex.{n}"),
        PublicMove::Place(tiles) => tiles,
    };
    let first = usize::from(tiles[0].square);
    let horizontal = if tiles.len() == 1 {
        (first % 15 > 0 && board[first - 1].is_some())
            || (first % 15 < 14 && board[first + 1].is_some())
    } else {
        tiles
            .iter()
            .all(|t| usize::from(t.square) / 15 == first / 15)
    };
    let (line, mut i, stride) = if horizontal {
        (first / 15 * 15, first % 15, 1)
    } else {
        (first % 15, first / 15, 15)
    };
    while i > 0 && board[line + (i - 1) * stride].is_some() {
        i -= 1;
    }
    let start = line + i * stride;
    let row = start / 15 + 1;
    let col = char::from(b'A' + (start % 15) as u8);
    let mut result = if horizontal {
        format!("{row}{col}.")
    } else {
        format!("{col}{row}.")
    };
    let mut through = false;
    while i < 15 {
        let square = line + i * stride;
        let Some(tile) = board[square] else { break };
        let old = !tiles.iter().any(|t| usize::from(t.square) == square);
        if through != old {
            result.push(if old { '(' } else { ')' });
            through = old;
        }
        result.push(char::from(
            if tile.blank { b'a' } else { b'A' } + tile.letter,
        ));
        i += 1;
    }
    if through {
        result.push(')');
    }
    result
}

impl Search {
    pub(super) fn start_siu(exe: &Path, data: &Path, dir: &Path, threads: usize) -> Result<Self> {
        let mut s = Self::spawn(Command::new(exe), dir, threads, false)?;
        let deadline = Instant::now() + Duration::from_secs(90);
        let id = s
            .siu_request("siu", "siuok", deadline)?
            .context("SIU handshake timed out")?;
        ensure!(
            id.lines().any(|l| l == "id protocol siu 0.3")
                && id.lines().any(|l| l.starts_with("id name MacondoZig ")),
            "unexpected SIU engine: {id}"
        );
        let path = data.to_str().context("non-Unicode SIU data path")?;
        ensure!(!path.contains(['\n', '\r']), "invalid path");
        let empty = "15/".repeat(14) + "15";
        let setup = format!(
            "setoption name DataPath value {path}\nsetoption name Threads value {threads}\nsetoption name Lexicon value NWL23\nposition cgp {empty} ABCDEFG/ 0/0 0 -lex NWL23\nisready"
        );
        s.siu_request(&setup, "readyok", deadline)?
            .context("SIU data load timed out")?;
        let warm = s
            .siu_request("go auto movetime 100", "bestmove ", deadline)?
            .context("SIU warmup timed out")?;
        ensure!(
            warm.lines()
                .any(|l| l.starts_with("info string provenance ")
                    && l.contains("lexicon=NWL23")
                    && !l.contains("leaves=none")),
            "missing NWL23 leaves: {warm}"
        );
        Ok(s)
    }

    fn siu_request(&mut self, cmd: &str, until: &str, deadline: Instant) -> Result<Option<String>> {
        let input = self.child.stdin.as_mut().context("closed SIU input")?;
        writeln!(input, "{cmd}")?;
        input.flush()?;
        let mut output = String::new();
        loop {
            let line = match self
                .lines
                .recv_timeout(deadline.saturating_duration_since(Instant::now()))
            {
                Ok(line) => line,
                Err(RecvTimeoutError::Timeout) => return Ok(None),
                Err(RecvTimeoutError::Disconnected) => bail!("SIU engine exited: {output}"),
            };
            ensure!(!line.starts_with("info string error "), "SIU {cmd}: {line}");
            output.push_str(&line);
            output.push('\n');
            if line.starts_with(until) {
                return Ok(Some(output));
            }
        }
    }

    pub fn choose_siu(
        &mut self,
        pos: &str,
        board: &Board,
        previous: Option<&(PublicMove, i32)>,
        ms: u64,
        deadline: Instant,
    ) -> Result<Option<String>> {
        let lm = previous
            .map(|(play, points)| format!(" -lm {} {points}", last_move(board, play)))
            .unwrap_or_default();
        let cmd = format!("position cgp {pos} -lex NWL23{lm}\ngo auto movetime {ms}");
        let Some(reply) = self.siu_request(&cmd, "bestmove ", deadline)? else {
            return Ok(None);
        };
        let best = reply
            .lines()
            .last()
            .and_then(|l| l.strip_prefix("bestmove "))
            .context("missing SIU bestmove")?;
        let mode = reply
            .lines()
            .find_map(|l| l.strip_prefix("info string mode "))
            .context("missing SIU mode")?;
        let status = reply
            .lines()
            .rev()
            .find(|l| l.starts_with("info sim status "))
            .unwrap_or("");
        let inference = reply
            .lines()
            .find(|l| l.starts_with("info infer leaves "))
            .unwrap_or("");
        // PEG points and endgame spread are not the raw move score. Ask for
        // the selected play explicitly, charging the round trip to this turn.
        let row = if best == "pass" {
            "pass 0".into()
        } else if let Some(tiles) = best.strip_prefix("ex.") {
            format!("ex {tiles} 0")
        } else {
            let (coord, word) = best
                .split_once('.')
                .with_context(|| format!("invalid SIU move: {reply}"))?;
            let Some(generated) =
                self.siu_request(&format!("go gen top 1 also {best}"), "bestmove ", deadline)?
            else {
                return Ok(None);
            };
            let prefix = format!("info gen move {best} score ");
            let score: i32 = generated
                .lines()
                .find_map(|l| l.strip_prefix(&prefix))
                .and_then(|s| s.split_whitespace().next())
                .with_context(|| format!("SIU missing {best}: {generated}"))?
                .parse()?;
            format!("{coord} {word} {score}")
        };
        Ok(Some(format!(
            "{row} [siu-auto {mode} ms={ms} {status} {inference}]"
        )))
    }
}
