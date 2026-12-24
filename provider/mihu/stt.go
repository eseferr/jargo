// Package mihu is Mihu's (mihu.ai) streaming speech-to-text, Umay Stream, over
// its WebSocket API: 16 kHz 16-bit mono PCM up as binary frames, partial and
// final transcripts down. A sentence closes when Umay hears about 0.8 s of
// silence, or earlier when the client flushes, which happens as the VAD reports
// the speech ended. The session stays open across a flush, so one connection
// carries every utterance of the call.
//
// https://developers.mihu.ai/stt/native-api
package mihu

import (
	"context"
	"encoding/json"
	"errors"
	"log/slog"
	"net/http"
	"net/url"
	"strconv"
	"strings"
	"time"

	"github.com/coder/websocket"
	"github.com/gojargo/jargo/errclass"
	"github.com/gojargo/jargo/internal/validate"
	"github.com/gojargo/jargo/language"
	"github.com/gojargo/jargo/service/stt"
	"github.com/gojargo/jargo/service/wsservice"
	"github.com/gojargo/jargo/service/wsutil"
)

// Mihu's speech-to-text servers, which keep the audio in their region and serve
// the same API.
const (
	// DefaultHost is the server in the EU.
	DefaultHost = "wss://stt.eu.mihu.ai"
	// HostTR is the server in Türkiye.
	HostTR = "wss://stt.tr.mihu.ai"
)

const (
	streamPath   = "/v1/stream"
	defaultModel = "umay-stream"
	// sampleRate is the one rate Umay Stream takes.
	sampleRate = 16000
)

// Close codes Mihu ends a session with besides a normal closure.
const (
	closeBusy     websocket.StatusCode = 1013 // the account's live-session limit is reached; try again
	closeBadParam websocket.StatusCode = 4400 // a query parameter was refused (e.g. the language)
)

// errNotJSON is a session message that does not parse.
//
//nolint:gochecknoglobals // sentinel error
var errNotJSON = errors.New("mihu: a session message that is not JSON")

// Server message types.
const (
	msgPartial = "partial"
	msgFinal   = "final"
	msgSpeaker = "speaker"
	msgUsage   = "usage"
	msgIgnored = "ignored"
)

// STTConfig configures the Mihu streaming STT service.
type STTConfig struct {
	// APIKey is the Mihu API key, sent as a bearer token. Required.
	APIKey string `validate:"required"`
	// Host overrides the server, with its scheme ("wss://", or "ws://" for an
	// on-premises installation without TLS); empty uses DefaultHost.
	Host string
	// Model is the streaming model; empty uses "umay-stream".
	Model string
	// Language of the audio, sent as its base code (tr, en, de, fr, it, ru,
	// es); the zero value leaves it to Mihu.
	Language language.Language
	// Hints bias recognition towards these words or phrases; Mihu takes them
	// for Turkish only. A hint may end in " :N" to boost it more.
	Hints []string
	// HintsScore is the weight of the hints; nil uses Mihu's default.
	HintsScore *float64
	// Normalize writes numbers, dates and amounts as text; nil uses Mihu's
	// default, which normalizes.
	Normalize *bool

	// TTFSP99 overrides the transcript latency the turn strategies size their
	// wait by; nil uses stt.DefaultTTFSP99 (not measured for Mihu yet), and
	// zero means no wait.
	TTFSP99 *time.Duration
	// Websocket configures the connection: whether and how it reconnects, and
	// how long it waits on a peer that has stopped answering.
	Websocket wsservice.Options
}

// Validate reports whether the configuration is usable.
func (c STTConfig) Validate() error { return validate.Struct(c) }

// STTService is the Mihu speech-to-text service NewSTT builds.
type STTService struct {
	*stt.StreamService
}

// NewSTT builds a Mihu streaming STT service.
func NewSTT(cfg STTConfig) *STTService {
	s := &STTService{}
	if cfg.Host == "" {
		cfg.Host = DefaultHost
	}
	cfg.Host = strings.TrimRight(cfg.Host, "/")
	if cfg.Model == "" {
		cfg.Model = defaultModel
	}
	s.StreamService = stt.NewStream("MihuSTT", &connector{cfg: cfg}, 0, stt.WithSelf(s))
	return s
}

type connector struct {
	cfg STTConfig
}

// Metadata reports the transcript latency and the model.
func (c *connector) Metadata() stt.Metadata {
	return stt.Metadata{TTFSP99: stt.TTFSP99Or(c.cfg.TTFSP99, stt.DefaultTTFSP99), Model: c.cfg.Model}
}

// SendSampleRate is 16 kHz whatever the service runs at, implementing
// stt.SendRater: Umay Stream takes no other rate.
func (c *connector) SendSampleRate(int) int { return sampleRate }

// WebsocketOptions hands the stream base the connection settings the
// configuration gives, implementing wsservice.Optioner.
func (c *connector) WebsocketOptions() wsservice.Options { return c.cfg.Websocket }

// endpoint is the session URL: Mihu takes every setting as a query parameter.
func (c *connector) endpoint() string {
	q := url.Values{}
	q.Set("model", c.cfg.Model)
	if base := c.cfg.Language.BaseCode(); base != "" {
		q.Set("language", base)
	}
	var hints []string
	for _, h := range c.cfg.Hints {
		if h = strings.TrimSpace(h); h != "" && !strings.ContainsAny(h, ",\r\n") {
			hints = append(hints, h)
		}
	}
	if len(hints) > 0 {
		q.Set("hints", strings.Join(hints, ","))
	}
	if c.cfg.HintsScore != nil {
		q.Set("hints_score", strconv.FormatFloat(*c.cfg.HintsScore, 'f', -1, 64))
	}
	if c.cfg.Normalize != nil {
		q.Set("normalize", strconv.FormatBool(*c.cfg.Normalize))
	}
	return c.cfg.Host + streamPath + "?" + q.Encode()
}

// Connect opens a transcription session.
func (c *connector) Connect(ctx context.Context, _ int) (stt.Stream, error) {
	header := http.Header{}
	header.Set("Authorization", "Bearer "+c.cfg.APIKey)
	conn, err := c.cfg.Websocket.Dial(ctx, c.endpoint(), header, wsutil.DefaultReadLimit)
	if err != nil {
		return nil, err
	}
	return &stream{conn: conn, ctx: ctx}, nil
}

// ClassifyError reads the close codes Mihu ends a session with, implementing
// stt.ErrorClassifier: a busy server is worth another try, a refused parameter
// is not.
func (c *connector) ClassifyError(err error) errclass.Category {
	switch websocket.CloseStatus(err) { //nolint:exhaustive // the other codes are left to the shared classification
	case closeBusy:
		return errclass.RateLimit
	case closeBadParam:
		return errclass.InvalidRequest
	default:
		return errclass.Unset
	}
}

// AwaitsIO reports that everything the sessions wait on is their wsutil
// connection, which lets go of the session's loop, implementing stt.IOAwaiter.
func (c *connector) AwaitsIO() bool { return true }

type stream struct {
	conn *wsutil.Conn
	ctx  context.Context
}

type message struct {
	Type string `json:"type"`
	Text string `json:"text"`
}

// Send writes a chunk of PCM as a binary frame.
func (s *stream) Send(audio []byte) error {
	if len(audio) == 0 {
		return nil
	}
	return s.conn.Write(s.ctx, websocket.MessageBinary, audio)
}

// Finalize asks Mihu to close the sentence now rather than wait for its own
// silence. Mihu does not mark the final that answers it, so the utterance is
// left to the turn strategies' wait.
func (s *stream) Finalize() error {
	return s.conn.Write(s.ctx, websocket.MessageText, []byte(`{"event":"flush"}`))
}

// Recv reads the next transcript: a partial is the sentence so far, unformatted;
// a final is the sentence with numbers and punctuation written out.
func (s *stream) Recv() ([]stt.Result, error) {
	for {
		_, data, err := s.conn.Read(s.ctx)
		if err != nil {
			return nil, err
		}
		var m message
		if err := json.Unmarshal(data, &m); err != nil {
			return nil, errNotJSON
		}
		switch m.Type {
		case msgPartial, msgFinal:
			if m.Text = strings.TrimSpace(m.Text); m.Text != "" {
				return []stt.Result{{Text: m.Text, Final: m.Type == msgFinal}}, nil
			}
		case msgSpeaker, msgUsage, msgIgnored:
		default:
			slog.Warn("skipping an unknown mihu message", "type", m.Type)
		}
	}
}

// Close tells Mihu the audio is over and closes the socket.
func (s *stream) Close() error {
	_ = s.conn.Write(context.Background(), websocket.MessageText, []byte(`{"event":"end"}`))
	return s.conn.Close(websocket.StatusNormalClosure, "")
}

// Websocket is the session's connection, implementing stt.WebsocketStream.
func (s *stream) Websocket() wsservice.Connection { return s.conn }
