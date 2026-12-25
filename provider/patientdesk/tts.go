package patientdesk

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"strings"

	"github.com/gojargo/jargo/frames"
	"github.com/gojargo/jargo/internal/awaitio"
	"github.com/gojargo/jargo/internal/ttsstream"
	"github.com/gojargo/jargo/internal/validate"
	"github.com/gojargo/jargo/service/tts"
)

const (
	defaultBaseURL  = "https://voice.patientdesk.ai"
	speechPath      = "/v1/audio/speech"
	defaultTTSModel = "alania-v2.5"
	defaultVoice    = "alania2-f1"
	defaultTTSRate  = 24000
)

// TTSConfig configures the Patientdesk TTS service.
type TTSConfig struct {
	// APIKey is the Patientdesk API key, sent as a bearer token. Required.
	APIKey string `validate:"required"`
	// BaseURL overrides the server; empty uses Patientdesk's.
	BaseURL string
	// Model is the speech model; empty uses "alania-v2.5".
	Model string
	// Voice is a voice ID; empty uses "alania2-f1".
	Voice string
	// Speed is the speaking rate, 0.7 to 1.4; nil omits it. Only alania-v2.5
	// takes one: another model refuses the request.
	Speed *float64
	// SampleRate of the audio asked for: 8000, 16000, 22050, 24000, 44100 or
	// 48000; zero uses 24000.
	SampleRate int
	// HTTPClient makes the requests; nil uses one with the standard library's
	// defaults. The service sends through a copy of it.
	HTTPClient *http.Client
}

// Validate reports whether the configuration is usable.
func (c TTSConfig) Validate() error { return validate.Struct(c) }

// TTSService is the Patientdesk text-to-speech service NewTTS builds.
type TTSService struct {
	*tts.Base
}

// NewTTS builds a Patientdesk TTS service. It asks for each sentence with a
// request of its own and plays the audio as it is made; an interruption closes
// the request.
func NewTTS(cfg TTSConfig) *TTSService {
	if cfg.BaseURL == "" {
		cfg.BaseURL = defaultBaseURL
	}
	cfg.BaseURL = strings.TrimRight(cfg.BaseURL, "/")
	if cfg.Model == "" {
		cfg.Model = defaultTTSModel
	}
	if cfg.Voice == "" {
		cfg.Voice = defaultVoice
	}
	if cfg.SampleRate == 0 {
		cfg.SampleRate = defaultTTSRate
	}
	s := &TTSService{}
	s.Base = tts.New("PatientdeskTTS", &synthesizer{cfg: cfg, http: awaitio.Client(cfg.HTTPClient)}, tts.WithSelf(s))
	return s
}

type synthesizer struct {
	cfg  TTSConfig
	http *http.Client
}

// SampleRate reports the rate the audio is asked for at.
func (s *synthesizer) SampleRate() int { return s.cfg.SampleRate }

// AwaitsIO reports that every request the synthesizer makes goes through an
// awaiting client, implementing tts.IOAwaiter.
func (s *synthesizer) AwaitsIO() bool { return true }

type speechRequest struct {
	Model string `json:"model"`
	Voice string `json:"voice"`
	Input string `json:"input"`
	// ResponseFormat is pcm: the default, wav, starts with a header that would
	// be played as sound.
	ResponseFormat string   `json:"response_format"`
	SampleRate     int      `json:"sample_rate"`
	Stream         bool     `json:"stream"`
	Speed          *float64 `json:"speed,omitempty"`
}

// RunTTS requests speech for text and streams the raw PCM downstream.
func (s *synthesizer) RunTTS(ctx context.Context, text, _ string, yield func(f frames.Frame) error) error {
	body, err := json.Marshal(speechRequest{
		Model: s.cfg.Model, Voice: s.cfg.Voice, Input: text,
		ResponseFormat: "pcm", SampleRate: s.cfg.SampleRate, Stream: true, Speed: s.cfg.Speed,
	})
	if err != nil {
		return err
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, s.cfg.BaseURL+speechPath, bytes.NewReader(body))
	if err != nil {
		return err
	}
	req.Header.Set("Authorization", "Bearer "+s.cfg.APIKey)
	req.Header.Set("Content-Type", "application/json")
	return ttsstream.Speech(s.http, req, text, ttsstream.PCMYielder(yield, s.cfg.SampleRate))
}
