package patientdesk

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/coder/websocket"
	"github.com/gojargo/jargo/errclass"
	"github.com/gojargo/jargo/service/stt"
)

const readyMessage = `{"type":"ready","model":"duyu-1","quota":{"remaining_s":7130}}`

type frame struct {
	typ  websocket.MessageType
	data string
}

// server is a fake Duyu endpoint: it answers the start message with ready, the
// first audio with reply, and reports what it is sent.
func server(t *testing.T, ready string, reply ...string) (string, chan http.Header, chan frame) {
	t.Helper()
	header, got := make(chan http.Header, 4), make(chan frame, 32)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != streamPath {
			http.NotFound(w, r)
			return
		}
		header <- r.Header.Clone()
		conn, err := websocket.Accept(w, r, nil)
		if err != nil {
			return
		}
		defer func() { _ = conn.CloseNow() }()
		send := func(m string) { _ = conn.Write(r.Context(), websocket.MessageText, []byte(m)) }
		for replied := false; ; {
			typ, data, err := conn.Read(r.Context())
			if err != nil {
				return
			}
			got <- frame{typ, string(data)}
			switch {
			case strings.Contains(string(data), `"start"`):
				send(ready)
			case typ == websocket.MessageBinary && !replied:
				replied = true
				for _, m := range reply {
					send(m)
				}
			}
		}
	}))
	t.Cleanup(srv.Close)
	return "ws" + strings.TrimPrefix(srv.URL, "http"), header, got
}

// refusing is a server that refuses every handshake.
func refusing(t *testing.T, status int, body string) string {
	t.Helper()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(status)
		_, _ = w.Write([]byte(body))
	}))
	t.Cleanup(srv.Close)
	return "ws" + strings.TrimPrefix(srv.URL, "http")
}

func next[T any](t *testing.T, c chan T) T {
	t.Helper()
	select {
	case v := <-c:
		return v
	case <-time.After(2 * time.Second):
		t.Fatal("nothing arrived")
		var zero T
		return zero
	}
}

func connectorOf(t *testing.T, cfg STTConfig) *connector {
	t.Helper()
	c, ok := NewSTT(cfg).Connector().(*connector)
	if !ok {
		t.Fatal("not a patientdesk connector")
	}
	return c
}

func TestSession(t *testing.T) {
	host, header, got := server(t, readyMessage,
		`{"type":"vad","prob":0.91,"active":true}`,
		`{"type":"segment_start","start":0.42}`,
		`{"type":"partial","text":"Yarın saat"}`,
		`{"type":"partial","text":" "}`,
		`{"type":"segment_end","end":3.10}`,
		`{"type":"final","text":"Yarın saat on dörtte.","start":0.42,"end":3.10}`,
		`{"type":"error","message":"no balance","code":"insufficient_balance"}`,
	)
	c := connectorOf(t, STTConfig{APIKey: "k", Host: host + "/", MinSilence: 600 * time.Millisecond, EagerFinal: true})
	s, err := c.Connect(context.Background(), 16000)
	if err != nil {
		t.Fatal(err)
	}
	if h := next(t, header); h.Get("Authorization") != "Bearer k" {
		t.Errorf("Authorization = %q", h.Get("Authorization"))
	}
	var start startMessage
	if err := json.Unmarshal([]byte(next(t, got).data), &start); err != nil {
		t.Fatal(err)
	}
	if want := (startMessage{"start", "duyu-1", 16000, true, true, 600}); start != want {
		t.Errorf("start %+v, want %+v", start, want)
	}

	// 20 ms chunks go out as 40 ms messages.
	chunk := strings.Repeat("a", 640)
	for range 3 {
		if err := s.Send([]byte(chunk)); err != nil {
			t.Fatal(err)
		}
	}
	if f := next(t, got); f.typ != websocket.MessageBinary || f.data != chunk+chunk {
		t.Errorf("audio of %d bytes", len(f.data))
	}

	for _, w := range []stt.Result{{Text: "Yarın saat"}, {Text: "Yarın saat on dörtte.", Final: true}} {
		r, err := s.Recv()
		if err != nil {
			t.Fatal(err)
		}
		if len(r) != 1 || r[0].Text != w.Text || r[0].Final != w.Final {
			t.Errorf("results %+v, want %+v", r, w)
		}
	}
	if _, err := s.Recv(); c.ClassifyError(err) != errclass.Quota {
		t.Errorf("error message: %v", err)
	}
	_ = s.Close()
	if f := next(t, got); f.data != `{"type":"stop"}` {
		t.Errorf("stop %+v", f)
	}
}

// TestRefused covers a refusal in the handshake and as the answer to the start
// message: Patientdesk does not document which one the stream limit gets.
func TestRefused(t *testing.T) {
	body := func(code string) string { return `{"error":{"message":"m","type":"t","code":"` + code + `"}}` }
	for _, c := range []struct {
		name      string
		status    int
		code      string
		want      errclass.Category
		permanent bool
	}{
		{"stream limit", 429, "rate_limit_exceeded", errclass.RateLimit, true},
		{"no balance", 402, "insufficient_balance", errclass.Quota, true},
		{"key", 401, "invalid_api_key", errclass.Authentication, false}, // permanent by its category
		{"key not checked", 401, "auth_unavailable", errclass.Server, false},
		{"busy", 503, "server_busy", errclass.Server, false},
	} {
		message, _, _ := server(t, `{"type":"error","message":"m","code":"`+c.code+`"}`)
		for way, host := range map[string]string{"handshake": refusing(t, c.status, body(c.code)), "message": message} {
			con := connectorOf(t, STTConfig{APIKey: "k", Host: host})
			_, err := con.Connect(context.Background(), 16000)
			if err == nil {
				t.Fatalf("%s by %s: accepted", c.name, way)
			}
			if got := con.ClassifyError(err); got != c.want {
				t.Errorf("%s by %s: %q, want %q", c.name, way, got, c.want)
			}
			if got := errors.Is(err, stt.ErrPermanent); got != c.permanent {
				t.Errorf("%s by %s: permanent %v", c.name, way, got)
			}
		}
	}

	// Without a code the status decides.
	con := connectorOf(t, STTConfig{APIKey: "k", Host: refusing(t, 429, "busy")})
	if _, err := con.Connect(context.Background(), 16000); !errors.Is(err, stt.ErrPermanent) {
		t.Errorf("429 without a body: %v", err)
	}
	// A call that already had its stream redials for it.
	con.opened = true
	if _, err := con.Connect(context.Background(), 16000); err == nil || errors.Is(err, stt.ErrPermanent) {
		t.Errorf("the limit on a redial: %v", err)
	}
}

func TestDefaults(t *testing.T) {
	c := connectorOf(t, STTConfig{APIKey: "k"})
	if c.cfg.Host != DefaultHost || c.Metadata().Model != "duyu-1" {
		t.Errorf("config %+v", c.cfg)
	}
	if (STTConfig{}).Validate() == nil || (TTSConfig{}).Validate() == nil {
		t.Error("a config without a key is valid")
	}
	if c.ClassifyError(errNotJSON) != errclass.Unset {
		t.Error("another error is left to the shared classification")
	}
}
