package patientdesk

import (
	"bytes"
	"encoding/json"
	"maps"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/gojargo/jargo/errclass"
	"github.com/gojargo/jargo/frames"
)

func TestSpeech(t *testing.T) {
	var body map[string]any
	pcm := bytes.Repeat([]byte{0x11, 0x22}, 64)
	status := http.StatusOK
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != speechPath || r.Header.Get("Authorization") != "Bearer k" {
			t.Errorf("request %s", r.URL.Path)
		}
		body = map[string]any{}
		_ = json.NewDecoder(r.Body).Decode(&body)
		w.WriteHeader(status)
		_, _ = w.Write(pcm)
	}))
	defer srv.Close()

	speak := func(cfg TTSConfig) ([]byte, int, error) {
		cfg.APIKey, cfg.BaseURL = "k", srv.URL+"/"
		s, ok := NewTTS(cfg).Synthesizer().(*synthesizer)
		if !ok {
			t.Fatal("not a patientdesk synthesizer")
		}
		var got []byte
		rate := 0
		err := s.RunTTS(t.Context(), "Merhaba", "", func(f frames.Frame) error {
			if a, ok := f.(*frames.TTSAudioRawFrame); ok {
				got, rate = append(got, a.Audio...), a.SampleRate
			}
			return nil
		})
		return got, rate, err
	}

	got, rate, err := speak(TTSConfig{})
	if err != nil || !bytes.Equal(got, pcm) || rate != 24000 {
		t.Errorf("%d bytes at %d: %v", len(got), rate, err)
	}
	want := map[string]any{
		"model": "alania-v2.5", "voice": "alania2-f1", "input": "Merhaba",
		"response_format": "pcm", "sample_rate": 24000.0, "stream": true,
	}
	if !maps.Equal(body, want) {
		t.Errorf("body %v, want %v", body, want)
	}

	speed := 1.2
	if _, rate, err = speak(TTSConfig{Voice: "alania2-emre", Speed: &speed, SampleRate: 48000}); err != nil || rate != 48000 {
		t.Errorf("rate %d: %v", rate, err)
	}
	if body["voice"] != "alania2-emre" || body["speed"] != 1.2 || body["sample_rate"] != 48000.0 {
		t.Errorf("body %v", body)
	}

	status = http.StatusPaymentRequired
	if got, _, err = speak(TTSConfig{}); errclass.Classify(err) != errclass.Quota || len(got) != 0 {
		t.Errorf("no balance: %d bytes, %v", len(got), err)
	}
}
