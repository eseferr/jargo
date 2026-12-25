// Package patientdesk is Patientdesk's (patientdesk.ai) Turkish speech: Duyu,
// streaming speech-to-text over a WebSocket, and Alania, text-to-speech over a
// streamed HTTP response.
//
// Duyu detects speech itself and closes a sentence after a pause; there is no
// message to close one earlier, so the wait after the last word is MinSilence.
//
// https://speech.patientdesk.ai/docs/stt/streaming
package patientdesk

import (
	"context"
	"encoding/json"
	"errors"
	"log/slog"
	"net/http"
	"strings"
	"time"

	"github.com/coder/websocket"
	"github.com/gojargo/jargo/errclass"
	"github.com/gojargo/jargo/internal/validate"
	"github.com/gojargo/jargo/service/stt"
	"github.com/gojargo/jargo/service/wsservice"
	"github.com/gojargo/jargo/service/wsutil"
)

const (
	// DefaultHost is Patientdesk's server.
	DefaultHost = "wss://voice.patientdesk.ai"

	streamPath      = "/v1/audio/stream"
	defaultSTTModel = "duyu-1"
	// readyTimeout bounds the wait for the server to accept the session.
	readyTimeout = 10 * time.Second
	// minFrame is the least audio Patientdesk asks for in one message.
	minFrame = 40 * time.Millisecond
)

// Server message types.
const (
	msgReady        = "ready"
	msgPartial      = "partial"
	msgFinal        = "final"
	msgError        = "error"
	msgVAD          = "vad"
	msgSegmentStart = "segment_start"
	msgSegmentEnd   = "segment_end"
	msgStopped      = "stopped"
)

// errNotJSON is a session message that does not parse.
//
//nolint:gochecknoglobals // sentinel error
var errNotJSON = errors.New("patientdesk: a session message that is not JSON")

// apiError is a refusal Patientdesk named with a code, in a session message or
// in the answer to the handshake.
type apiError struct {
	code string
	err  error // the refused handshake, nil for a session message
}

func (e *apiError) Error() string {
	if e.err != nil {
		return "patientdesk: " + e.code + ": " + e.err.Error()
	}
	return "patientdesk: " + e.code
}

func (e *apiError) Unwrap() error { return e.err }

// category is what the code means; Unset for one that says no more than its
// HTTP status.
func (e *apiError) category() errclass.Category {
	switch e.code {
	case "rate_limit_exceeded":
		return errclass.RateLimit
	case "quota_exceeded", "insufficient_balance":
		return errclass.Quota
	case "missing_api_key", "invalid_api_key", "invalid_token", "token_expired":
		return errclass.Authentication
	case "bad_request", "invalid_request", "invalid_json", "model_not_found":
		return errclass.InvalidRequest
	case "auth_unavailable", "model_loading", "server_busy", "high_demand", "engine_error":
		return errclass.Server
	default:
		return errclass.Unset
	}
}

// STTConfig configures the Patientdesk streaming STT service.
type STTConfig struct {
	// APIKey is the Patientdesk API key, sent as a bearer token. Required.
	APIKey string `validate:"required"`
	// Host overrides the server, with its scheme; empty uses DefaultHost.
	Host string
	// Model is the streaming model; empty uses "duyu-1".
	Model string
	// SampleRate of the audio sent; zero uses the pipeline's input rate.
	SampleRate int
	// MinSilence is the pause that closes a sentence, 200 ms to 2 s; zero
	// leaves it to Patientdesk (500 ms).
	MinSilence time.Duration
	// EagerFinal lets the model close a sentence before MinSilence has passed,
	// from a pause of 400 ms on.
	EagerFinal bool

	// TTFSP99 overrides the transcript latency the turn strategies size their
	// wait by; nil uses stt.DefaultTTFSP99 (not measured for Patientdesk yet),
	// and zero means no wait.
	TTFSP99 *time.Duration
	// Websocket configures the connection: whether and how it reconnects, and
	// how long it waits on a peer that has stopped answering.
	Websocket wsservice.Options
}

// Validate reports whether the configuration is usable.
func (c STTConfig) Validate() error { return validate.Struct(c) }

// STTService is the Patientdesk speech-to-text service NewSTT builds.
type STTService struct {
	*stt.StreamService
}

// NewSTT builds a Patientdesk streaming STT service.
func NewSTT(cfg STTConfig) *STTService {
	s := &STTService{}
	if cfg.Host == "" {
		cfg.Host = DefaultHost
	}
	cfg.Host = strings.TrimRight(cfg.Host, "/")
	if cfg.Model == "" {
		cfg.Model = defaultSTTModel
	}
	s.StreamService = stt.NewStream("PatientdeskSTT", &connector{cfg: cfg}, cfg.SampleRate, stt.WithSelf(s))
	return s
}

type connector struct {
	cfg STTConfig
	// opened is whether a session was accepted. It is only used on the
	// session's loop.
	opened bool
}

// Metadata reports the transcript latency and the model.
func (c *connector) Metadata() stt.Metadata {
	return stt.Metadata{TTFSP99: stt.TTFSP99Or(c.cfg.TTFSP99, stt.DefaultTTFSP99), Model: c.cfg.Model}
}

// WebsocketOptions hands the stream base the connection settings the
// configuration gives, implementing wsservice.Optioner.
func (c *connector) WebsocketOptions() wsservice.Options { return c.cfg.Websocket }

type startMessage struct {
	Type         string `json:"type"`
	Model        string `json:"model"`
	SampleRate   int    `json:"sampleRate"`
	Partials     bool   `json:"partials"`
	EagerFinal   bool   `json:"eager_final"`
	MinSilenceMS int64  `json:"min_silence_ms,omitempty"`
}

// Connect opens a transcription session and waits for the server to accept it.
//
// A key carries only a few streams at a time. When the first session is refused
// for that, the failure is permanent: redialing would leave the user unheard
// for as long as it is tried, while the application could turn to something
// else. A session lost later is redialed, since the stream it held may take a
// moment to be given back. An account with no balance left is refused for good
// either way.
func (c *connector) Connect(ctx context.Context, sampleRate int) (stt.Stream, error) {
	s, err := c.connect(ctx, sampleRate)
	if err == nil {
		c.opened = true
		return s, nil
	}
	cat := c.ClassifyError(err)
	if cat == errclass.Unset {
		cat = errclass.Classify(err)
	}
	if cat == errclass.Quota || cat == errclass.RateLimit && !c.opened {
		return nil, stt.Permanent(err)
	}
	return nil, err
}

func (c *connector) connect(ctx context.Context, sampleRate int) (*stream, error) {
	header := http.Header{}
	header.Set("Authorization", "Bearer "+c.cfg.APIKey)
	conn, err := c.cfg.Websocket.Dial(ctx, c.cfg.Host+streamPath, header, wsutil.DefaultReadLimit)
	if err != nil {
		return nil, handshakeError(err)
	}
	s := &stream{conn: conn, ctx: ctx, minBytes: int(minFrame.Seconds()*float64(sampleRate)) * 2}
	if err := s.start(c.cfg, sampleRate); err != nil {
		_ = conn.Close(websocket.StatusNormalClosure, "")
		return nil, err
	}
	return s, nil
}

// handshakeError gives a refused handshake the code its body names.
func handshakeError(err error) error {
	refused, ok := errors.AsType[*wsutil.HandshakeError](err)
	if !ok {
		return err
	}
	var body struct {
		Error struct {
			Code string `json:"code"`
		} `json:"error"`
	}
	if json.Unmarshal(refused.Body, &body) != nil || body.Error.Code == "" {
		return err
	}
	return &apiError{code: body.Error.Code, err: err}
}

// ClassifyError reads the code Patientdesk refused with, implementing
// stt.ErrorClassifier.
func (c *connector) ClassifyError(err error) errclass.Category {
	if e, ok := errors.AsType[*apiError](err); ok {
		return e.category()
	}
	return errclass.Unset
}

// AwaitsIO reports that everything the sessions wait on is their wsutil
// connection, which lets go of the session's loop, implementing stt.IOAwaiter.
func (c *connector) AwaitsIO() bool { return true }

type stream struct {
	conn     *wsutil.Conn
	ctx      context.Context
	minBytes int
	pending  []byte // audio short of minBytes
}

type message struct {
	Type string `json:"type"`
	Text string `json:"text"`
	Code string `json:"code"`
}

func (s *stream) start(cfg STTConfig, sampleRate int) error {
	data, err := json.Marshal(startMessage{
		Type: "start", Model: cfg.Model, SampleRate: sampleRate, Partials: true,
		EagerFinal: cfg.EagerFinal, MinSilenceMS: cfg.MinSilence.Milliseconds(),
	})
	if err != nil {
		return err
	}
	if err := s.conn.Write(s.ctx, websocket.MessageText, data); err != nil {
		return err
	}
	read := func(ctx context.Context) ([]byte, error) {
		_, data, err := s.conn.Read(ctx)
		return data, err
	}
	ready := func(data []byte) (bool, error) {
		m, err := parse(data)
		return m.Type == msgReady, err
	}
	return wsservice.ReceiveUntilConfirmed(s.ctx, read, ready, readyTimeout)
}

// parse reads a server message; an error message is returned as the error.
func parse(data []byte) (message, error) {
	var m message
	if json.Unmarshal(data, &m) != nil {
		return m, errNotJSON
	}
	if m.Type == msgError {
		return m, &apiError{code: m.Code}
	}
	return m, nil
}

// Send writes PCM as binary frames of at least minFrame.
func (s *stream) Send(audio []byte) error {
	s.pending = append(s.pending, audio...)
	if len(s.pending) == 0 || len(s.pending) < s.minBytes {
		return nil
	}
	frame := s.pending
	s.pending = nil
	return s.conn.Write(s.ctx, websocket.MessageBinary, frame)
}

// Recv reads the next transcript: a partial is the sentence so far, a final the
// whole sentence.
func (s *stream) Recv() ([]stt.Result, error) {
	for {
		_, data, err := s.conn.Read(s.ctx)
		if err != nil {
			return nil, err
		}
		m, err := parse(data)
		if err != nil {
			return nil, err
		}
		switch m.Type {
		case msgPartial, msgFinal:
			if m.Text = strings.TrimSpace(m.Text); m.Text != "" {
				return []stt.Result{{Text: m.Text, Final: m.Type == msgFinal}}, nil
			}
		case msgReady, msgVAD, msgSegmentStart, msgSegmentEnd, msgStopped:
		default:
			slog.Warn("skipping an unknown patientdesk message", "type", m.Type)
		}
	}
}

// Close tells Patientdesk the audio is over and closes the socket.
func (s *stream) Close() error {
	_ = s.conn.Write(context.Background(), websocket.MessageText, []byte(`{"type":"stop"}`))
	return s.conn.Close(websocket.StatusNormalClosure, "")
}

// Websocket is the session's connection, implementing stt.WebsocketStream.
func (s *stream) Websocket() wsservice.Connection { return s.conn }
