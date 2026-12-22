// SPDX-License-Identifier: MIT OR Apache-2.0
//
// License note: this source file is MIT OR Apache-2.0, like the rest of Crab.
// It imports Macondo (github.com/domino14/macondo, GPL-3.0) as a library, so
// any binary built from it links Macondo and is a GPL-3.0 program. It is not
// part of the crab release, and is built only against the user's own Macondo
// checkout, by macondo_e2e.py. No Macondo code is copied here; it only calls
// Macondo's public API.
//
// Command crabbotclient sends one Woogles bot request and checks the reply.
//
// It plays the part of liwords: it reads a game from a GCG, wraps it in a
// macondo BotRequest (the protobuf liwords publishes on NATS subject
// `bot.commands`) and waits for the BotResponse on a reply subject, as
// liwords' bot watchdog does. Macondo's bot server (cmd/bot), with crab as
// its engine, answers it.
//
// Before sending, it replays the whole history exactly as Macondo's bot does
// (bot.Deserialize: NewFromHistory, then PlayToTurn). The bot discards a
// replay error, so a history it cannot replay would be answered for the
// wrong turn; here a replay error fails loudly. It then checks the position
// the bot will search: the player on turn, their rack, both scores and the
// turn number, against -expect. After the reply it checks that the move is
// there, that it answers this request, that Macondo finds it legal from the
// on-turn rack, and that Macondo scores it as the reply says.
//
// It is built with Macondo's module (macondo_e2e.py runs `go build` on this
// file with the Macondo checkout as the working directory), so it uses
// Macondo's own protobuf, GCG and game code. Nothing is written into the
// checkout.
//
// Output: one PREFLIGHT line, then MOVE ... on success; FAIL <reason> and a
// nonzero exit otherwise.
//
// With -check "TYPE POSITION TILES SCORE" it sends nothing: it checks that
// move (TYPE TILE_PLACEMENT_MOVE, EXCHANGE or PASS; POSITION and TILES "-"
// where they do not apply) against the replayed position exactly as it
// checks a reply, and prints OK or FAIL. macondo_e2e.py uses it to prove
// that illegal replies are refused.
package main

import (
	"flag"
	"fmt"
	"os"
	"strings"
	"time"

	"github.com/nats-io/nats.go"
	"google.golang.org/protobuf/proto"

	"github.com/domino14/macondo/config"
	"github.com/domino14/macondo/game"
	"github.com/domino14/macondo/gcgio"
	pb "github.com/domino14/macondo/gen/api/proto/macondo"
)

func main() {
	url := flag.String("nats", nats.DefaultURL, "NATS server")
	gcg := flag.String("gcg", "", "game file")
	lexicon := flag.String("lexicon", "", "lexicon for the game")
	racks := flag.String("racks", "", "both players' racks, as RACK1,RACK2 (player order)")
	botName := flag.String("bot", "HASTY_BOT", "BotRequest_BotCode")
	requestID := flag.String("request", "crab-e2e", "the request id to send and expect back")
	expect := flag.String("expect", "", "the position the bot must search: NICK RACK SCORE/OTHERSCORE TURN")
	timeout := flag.Duration("timeout", 60*time.Second, "how long to wait")
	check := flag.String("check", "", "check this move instead of asking the bot: TYPE POSITION TILES SCORE")
	flag.Parse()

	cfg := &config.Config{}
	cfg.Load()
	f, err := os.Open(*gcg)
	must(err, "open gcg")
	hist, err := gcgio.ParseGCGAs(cfg, f, *lexicon)
	must(err, "parse gcg")
	if *racks != "" {
		hist.LastKnownRacks = strings.Split(*racks, ",")
	}

	// The bot's own replay (bot/bot.go Deserialize), with its error kept.
	boardLayout, ldName, variant := game.HistoryToVariant(hist)
	rules, err := game.NewBasicGameRules(cfg, hist.Lexicon, boardLayout, ldName, variant)
	must(err, "rules")
	g, err := game.NewFromHistory(hist, rules, 0)
	must(err, "replay: new game")
	must(g.PlayToTurn(len(hist.Events)), "replay: PlayToTurn")
	onturn := g.PlayerOnTurn()
	rack := sorted(g.RackLettersFor(onturn))
	got := fmt.Sprintf("%s %s %d/%d %d", hist.Players[onturn].Nickname, rack,
		g.PointsFor(onturn), g.PointsFor(1-onturn), g.Turn())
	fmt.Printf("PREFLIGHT %s\n", got)
	if *expect != "" {
		want := strings.Fields(*expect)
		if len(want) == 4 {
			want[1] = sorted(want[1])
		}
		if strings.Join(want, " ") != got {
			fail("the bot would search %q, not the expected %q", got, *expect)
		}
	}

	if *check != "" {
		f := strings.Fields(*check)
		if len(f) != 4 {
			fail("-check wants TYPE POSITION TILES SCORE")
		}
		var score int32
		if _, err := fmt.Sscan(f[3], &score); err != nil {
			fail("-check score %q", f[3])
		}
		ev := &pb.GameEvent{Type: pb.GameEvent_Type(pb.GameEvent_Type_value[f[0]]), Score: score}
		switch ev.Type {
		case pb.GameEvent_TILE_PLACEMENT_MOVE:
			ev.Position, ev.PlayedTiles = f[1], f[2]
		case pb.GameEvent_EXCHANGE:
			ev.Exchanged = f[2]
		}
		if _, known := pb.GameEvent_Type_value[f[0]]; !known {
			fail("-check type %q", f[0])
		}
		must(checkMove(g, onturn, ev), "illegal move")
		fmt.Println("OK")
		return
	}

	code, ok := pb.BotRequest_BotCode_value[*botName]
	if !ok {
		fail("unknown bot %s", *botName)
	}
	req := &pb.BotRequest{GameHistory: hist, BotType: pb.BotRequest_BotCode(code), RequestId: *requestID}
	data, err := proto.Marshal(req)
	must(err, "marshal")
	nc, err := nats.Connect(*url)
	must(err, "connect")
	defer nc.Close()
	start := time.Now()
	msg, err := nc.Request("bot.commands", data, *timeout)
	must(err, "request")
	resp := &pb.BotResponse{}
	must(proto.Unmarshal(msg.Data, resp), "unmarshal")
	if e := resp.GetError(); e != "" {
		fail("the bot answered an error: %s", e)
	}
	if resp.GetRequestId() != *requestID {
		fail("the reply is for request %q, not %q", resp.GetRequestId(), *requestID)
	}
	ev := resp.GetMove()
	if ev == nil {
		fail("the reply holds no move")
	}

	must(checkMove(g, onturn, ev), "illegal reply")
	fmt.Printf("MOVE type=%v position=%s tiles=%s score=%d request=%s game=%s took=%v\n",
		ev.GetType(), ev.GetPosition(), ev.GetPlayedTiles(), ev.GetScore(), resp.GetRequestId(), resp.GetGameId(),
		time.Since(start).Round(time.Millisecond))
}

// checkMove says whether ev is a legal move for the player on turn in g, and
// scored as Macondo scores it: a placement from their rack that Macondo
// validates and scores the same; an exchange of tiles on their rack, at most
// the bag's count, with at least the exchange limit in the bag, for 0; a pass
// for 0. Anything else is refused.
func checkMove(g *game.Game, onturn int, ev *pb.GameEvent) error {
	rack := g.RackLettersFor(onturn)
	switch ev.GetType() {
	case pb.GameEvent_TILE_PLACEMENT_MOVE:
		m, err := g.CreateAndScorePlacementMove(ev.GetPosition(), ev.GetPlayedTiles(), rack, false)
		if err != nil {
			return fmt.Errorf("%s %s does not fit the board and the rack %s: %v", ev.GetPosition(), ev.GetPlayedTiles(), rack, err)
		}
		if _, err := g.ValidateMove(m); err != nil {
			return fmt.Errorf("%s %s: %v", ev.GetPosition(), ev.GetPlayedTiles(), err)
		}
		if m.Score() != int(ev.GetScore()) {
			return fmt.Errorf("%s %s scores %d, not %d", ev.GetPosition(), ev.GetPlayedTiles(), m.Score(), ev.GetScore())
		}
	case pb.GameEvent_EXCHANGE:
		tiles := ev.GetExchanged()
		if tiles == "" || len([]rune(tiles)) > g.RackSize() {
			return fmt.Errorf("an exchange of %q tiles", tiles)
		}
		left := []rune(rack)
		for _, t := range tiles {
			i := runeIndex(left, t)
			if i < 0 {
				return fmt.Errorf("exchanged %q, but %q is not on the rack %s", tiles, string(t), rack)
			}
			left = append(left[:i], left[i+1:]...)
		}
		bag := g.Bag().TilesRemaining()
		if bag < g.ExchangeLimit() || len([]rune(tiles)) > bag {
			return fmt.Errorf("exchanged %d tiles with %d in the bag (limit %d)", len([]rune(tiles)), bag, g.ExchangeLimit())
		}
		if ev.GetScore() != 0 {
			return fmt.Errorf("an exchange scored %d", ev.GetScore())
		}
	case pb.GameEvent_PASS:
		if ev.GetScore() != 0 {
			return fmt.Errorf("a pass scored %d", ev.GetScore())
		}
	default:
		return fmt.Errorf("unexpected move type %v", ev.GetType())
	}
	return nil
}

func runeIndex(rs []rune, r rune) int {
	for i, x := range rs {
		if x == r {
			return i
		}
	}
	return -1
}

// sorted puts a rack's letters in order, so racks compare as multisets.
func sorted(rack string) string {
	r := []rune(rack)
	for i := 1; i < len(r); i++ {
		for j := i; j > 0 && r[j] < r[j-1]; j-- {
			r[j], r[j-1] = r[j-1], r[j]
		}
	}
	return string(r)
}

func must(err error, what string) {
	if err != nil {
		fail("%s: %v", what, err)
	}
}

func fail(format string, args ...any) {
	fmt.Printf("FAIL "+format+"\n", args...)
	os.Exit(1)
}
