package mihu

import (
	"context"
	"net/http"
	"net/http/httptest"
	"net/url"
	"strings"
	"testing"
	"time"

	"github.com/coder/websocket"
	"github.com/gojargo/jargo/errclass"
	"github.com/gojargo/jargo/language"
	"github.com/gojargo/jargo/service/stt"
)

// frame is one message the fake server read.
type frame struct {
	typ  websocket.MessageType
	data string
}

// server starts a fake Umay Stream endpoint: it records the handshake and what
// it is sent, writes reply once the first audio arrives, and closes with code
// when it is not zero.
func server(
	t *testing.T, reply []string, code websocket.StatusCode,
) (string, chan url.Values, chan http.Header, chan frame) {
	t.Helper()
	query, header, got := make(chan url.Values, 1), make(chan http.Header, 1), make(chan frame, 32)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != streamPath {
			http.NotFound(w, r)
			return
		}
		query <- r.URL.Query()
		header <- r.Header.Clone()
		conn, err := websocket.Accept(w, r, nil)
		if err != nil {
			return
		}
		defer func() { _ = conn.CloseNow() }()
		ctx := r.Context()
		replied := false
		for {
			typ, data, err := conn.Read(ctx)
			if err != nil {
				return
			}
			got <- frame{typ, string(data)}
			if typ != websocket.MessageBinary || replied {
				continue
			}
			replied = true
			for _, m := range reply {
				if conn.Write(ctx, websocket.MessageText, []byte(m)) != nil {
					return
				}
			}
			if code != 0 {
				_ = conn.Close(code, "")
				return
			}
		}
	}))
	t.Cleanup(srv.Close)
	return "ws" + strings.TrimPrefix(srv.URL, "http"), query, header, got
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

// connectorOf is the connector NewSTT built.
func connectorOf(t *testing.T, svc *STTService) *connector {
	t.Helper()
	c, ok := svc.Connector().(*connector)
	if !ok {
		t.Fatal("not a mihu connector")
	}
	return c
}

func connect(t *testing.T, cfg STTConfig) (*connector, *stream) {
	t.Helper()
	c := connectorOf(t, NewSTT(cfg))
	st, err := c.Connect(context.Background(), sampleRate)
	if err != nil {
		t.Fatalf("Connect: %v", err)
	}
	s, ok := st.(*stream)
	if !ok {
		t.Fatal("not a mihu stream")
	}
	t.Cleanup(func() { _ = s.Close() })
	return c, s
}

func TestSessionQueryAndTranscripts(t *testing.T) {
	host, query, header, got := server(t, []string{
		`{"type":"partial","text":"adresiniz şirin","segment":0}`,
		`{"type":"speaker","speaker":"S1","gender":"female","percent":97}`,
		`{"type":"partial","text":" ","segment":0}`,
		`{"type":"final","text":"Adresiniz Şirinyer Mahallesi.","segment":0,"start":0.4,"end":3.1}`,
	}, 0)
	score, normalize := 2.5, true
	_, s := connect(t, STTConfig{
		APIKey: "k", Host: host + "/", Language: language.Turkish,
		Hints: []string{" Şirinyer ", "a,b", "", "Makki :3"}, HintsScore: &score, Normalize: &normalize,
	})

	q, h := next(t, query), next(t, header)
	if h.Get("Authorization") != "Bearer k" {
		t.Errorf("Authorization = %q", h.Get("Authorization"))
	}
	for k, want := range map[string]string{
		"model": "umay-stream", "language": "tr", "hints": "Şirinyer,Makki :3",
		"hints_score": "2.5", "normalize": "true",
	} {
		if q.Get(k) != want {
			t.Errorf("%s = %q, want %q", k, q.Get(k), want)
		}
	}

	if err := s.Send([]byte{1, 2, 3, 4}); err != nil {
		t.Fatal(err)
	}
	if f := next(t, got); f.typ != websocket.MessageBinary || f.data != "\x01\x02\x03\x04" {
		t.Errorf("audio frame %+v", f)
	}
	want := []stt.Result{{Text: "adresiniz şirin"}, {Text: "Adresiniz Şirinyer Mahallesi.", Final: true}}
	for _, w := range want {
		r, err := s.Recv()
		if err != nil {
			t.Fatal(err)
		}
		if len(r) != 1 || r[0].Text != w.Text || r[0].Final != w.Final {
			t.Errorf("results %+v, want %+v", r, w)
		}
	}

	if err := s.Finalize(); err != nil {
		t.Fatal(err)
	}
	if f := next(t, got); f.typ != websocket.MessageText || f.data != `{"event":"flush"}` {
		t.Errorf("flush %+v", f)
	}
	_ = s.Close()
	if f := next(t, got); f.data != `{"event":"end"}` {
		t.Errorf("end %+v", f)
	}
}

func TestSessionDefaults(t *testing.T) {
	host, query, _, _ := server(t, nil, 0)
	c, _ := connect(t, STTConfig{APIKey: "k", Host: host})
	q := next(t, query)
	if q.Get("model") != "umay-stream" || q.Has("language") || q.Has("hints") || q.Has("normalize") {
		t.Errorf("query %v", q)
	}
	if c.SendSampleRate(8000) != 16000 || c.SendSampleRate(48000) != 16000 {
		t.Error("audio is sent at 16 kHz only")
	}
	if m := c.Metadata(); m.Model != "umay-stream" || m.TTFSP99 == nil || *m.TTFSP99 != stt.DefaultTTFSP99 {
		t.Errorf("metadata %+v", m)
	}
	if connectorOf(t, NewSTT(STTConfig{APIKey: "k"})).cfg.Host != DefaultHost {
		t.Error("default host")
	}
}

func TestCloseCodes(t *testing.T) {
	for code, want := range map[websocket.StatusCode]errclass.Category{
		closeBusy: errclass.RateLimit, closeBadParam: errclass.InvalidRequest, websocket.StatusInternalError: errclass.Unset,
	} {
		host, _, _, _ := server(t, nil, code)
		c, s := connect(t, STTConfig{APIKey: "k", Host: host})
		if err := s.Send([]byte{0, 0}); err != nil {
			t.Fatal(err)
		}
		_, err := s.Recv()
		if err == nil {
			t.Fatalf("%d: no error", code)
		}
		if got := c.ClassifyError(err); got != want {
			t.Errorf("%d: %q, want %q", code, got, want)
		}
	}
	if (&connector{}).ClassifyError(errNotJSON) != errclass.Unset {
		t.Error("another error is left to the shared classification")
	}
}
