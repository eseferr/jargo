package anthropic

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/gojargo/jargo/frames"
	"github.com/gojargo/jargo/service/llm"
)

// TestThinkingBindingControl checks which requests ask for a thinking block
// that no longer matches its conversation to be dropped.
func TestThinkingBindingControl(t *testing.T) {
	const want = `{"block_binding":{"prefix_mismatch_behavior":"drop_block"},"type":"adaptive"}`
	cases := map[string]struct {
		cfg      Config
		thinking string
		control  bool
	}{
		"effort default":    {Config{Model: "claude-haiku-5-5"}, want, true},
		"explicit effort":   {Config{Model: "claude-opus-5-6", Effort: "medium"}, want, true},
		"explicit adaptive": {Config{Model: "claude-fable-5-1", Thinking: &ThinkingConfig{Type: "adaptive"}}, want, true},
		"thinking off": {
			Config{Model: "claude-haiku-5-5", Thinking: &ThinkingConfig{Type: "disabled"}},
			`{"type":"disabled"}`, false,
		},
		"between tools default": {Config{Model: "claude-sonnet-5-5"}, `{"type":"between_tools"}`, false},
		"older model":           {Config{Model: "claude-fable-5"}, "", false},
		"dated older model":     {Config{Model: "claude-opus-5-20260630"}, `{"type":"disabled"}`, false},
		"thinking through extra": {
			Config{Model: "claude-haiku-5-5", Extra: map[string]any{"thinking": map[string]any{"type": "adaptive"}}},
			`{"type":"adaptive"}`, false,
		},
		"backend without betas": {Config{Model: "claude-haiku-5-5", OmitInterleavedThinkingBeta: true}, "", false},
	}
	for name, c := range cases {
		t.Run(name, func(t *testing.T) {
			var beta, thinking string
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				beta = strings.Join(r.Header.Values("anthropic-beta"), ",")
				raw, _ := io.ReadAll(r.Body)
				var body struct {
					Thinking map[string]any `json:"thinking"`
				}
				_ = json.Unmarshal(raw, &body)
				if body.Thinking != nil {
					b, _ := json.Marshal(body.Thinking)
					thinking = string(b)
				}
				w.Header().Set("Content-Type", "application/json")
				_, _ = w.Write([]byte(`{"id":"m1","type":"message","role":"assistant","model":"claude",` +
					`"content":[{"type":"text","text":"ok"}],"stop_reason":"end_turn",` +
					`"usage":{"input_tokens":1,"output_tokens":1}}`))
			}))
			t.Cleanup(srv.Close)
			c.cfg.APIKey, c.cfg.BaseURL = "k", srv.URL
			convo := frames.NewLLMContext("sys")
			convo.AddUserMessage("hi")
			if _, err := NewLLM(c.cfg).RunInference(t.Context(), convo, llm.InferenceOptions{}); err != nil {
				t.Fatalf("RunInference: %v", err)
			}
			if thinking != c.thinking {
				t.Errorf("thinking = %s, want %s", thinking, c.thinking)
			}
			if got := strings.Contains(beta, thinkingBindingBeta); got != c.control {
				t.Errorf("anthropic-beta = %q, control wanted: %v", beta, c.control)
			}
		})
	}
}

// TestDroppedThinkingIsNoted checks a dropped block reported by a response is
// noticed, and an empty report is not taken for one.
func TestDroppedThinkingIsNoted(t *testing.T) {
	for report, want := range map[string]bool{
		`[]`: false,
		`[{"type":"thinking_dropped","path":"messages.9.content.0","reason":"prefix_binding_mismatch"}]`: true,
	} {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
			w.Header().Set("Content-Type", "text/event-stream")
			_, _ = w.Write([]byte("event: message_start\ndata: " + `{"type":"message_start","message":{"id":"m1",` +
				`"type":"message","role":"assistant","content":[],"input_transformations":` + report +
				`,"usage":{"input_tokens":1,"output_tokens":1}}}` + "\n\n" +
				"event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n"))
		}))
		t.Cleanup(srv.Close)
		svc := NewLLM(Config{APIKey: "k", BaseURL: srv.URL, Model: "claude-haiku-5-5"})
		convo := frames.NewLLMContext("sys")
		convo.AddUserMessage("hi")
		if err := svc.GenerateWithTools(t.Context(), convo, discardSink{}); err != nil {
			t.Fatalf("GenerateWithTools: %v", err)
		}
		if svc.thinkingDropped != want {
			t.Errorf("%s: noted = %v, want %v", report, svc.thinkingDropped, want)
		}
	}
}
