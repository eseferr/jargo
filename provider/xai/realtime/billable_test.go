package realtime_test

import (
	"context"
	"sync"
	"testing"

	"github.com/gojargo/jargo/event"
	"github.com/gojargo/jargo/frames"
	"github.com/gojargo/jargo/pipeline"
	"github.com/gojargo/jargo/provider/xai/realtime"
)

// usageReports runs the service against srv with usage metrics on (or off) and
// returns the billed audio seconds and the token usage reports it pushed once
// count responses are done.
func usageReports(t *testing.T, srv *fakeRealtime, usage bool, count int) ([]float64, []frames.LLMTokenUsage) {
	t.Helper()
	task := pipeline.NewWorker(pipeline.New(realtime.New(realtime.Config{APIKey: "k", BaseURL: srv.wsURL()})),
		pipeline.WorkerConfig{
			ReachedDownstreamFilter: pipeline.AnyFrame,
			Params: pipeline.Params{
				AudioInSampleRate: 24000, AudioOutSampleRate: 24000,
				EnableUsageMetrics: usage,
			},
		})
	var mu sync.Mutex
	var seconds []float64
	var tokens []frames.LLMTokenUsage
	ends := 0
	event.On(&task.Registry, pipeline.EventFrameReachedDownstream, func(_ context.Context, f frames.Frame) {
		mu.Lock()
		defer mu.Unlock()
		switch fr := f.(type) {
		case *frames.LLMFullResponseEndFrame:
			ends++
		case *frames.MetricsFrame:
			for _, d := range fr.Data {
				switch m := d.(type) {
				case frames.RealtimeUsageMetricsData:
					seconds = append(seconds, m.Value.BillableAudioSeconds)
				case frames.LLMUsageMetricsData:
					tokens = append(tokens, m.Value)
				}
			}
		}
	})
	done := make(chan error, 1)
	go func() { done <- task.Run(context.Background()) }()
	waitFor(t, func() bool {
		mu.Lock()
		defer mu.Unlock()
		return ends >= count
	})
	task.StopWhenDone()
	<-done
	mu.Lock()
	defer mu.Unlock()
	return seconds, tokens
}

// TestBillableAudioSeconds checks the audio xAI bills by time is reported as
// realtime usage, from either place xAI puts the usage, and that its zero token
// counts are not reported as a token usage.
func TestBillableAudioSeconds(t *testing.T) {
	srv := newFakeRealtime(t, ready(
		`{"type":"response.created"}`,
		`{"type":"response.done","usage":{"total_tokens":0,"input_tokens":0,"output_tokens":0,`+
			`"billable_audio_seconds":2.5,"output_audio_seconds":1.5}}`,
		`{"type":"response.created"}`,
		`{"type":"response.done","response":{"status":"completed","usage":{"total_tokens":0,`+
			`"billable_audio_seconds":1.25}}}`,
	))
	seconds, tokens := usageReports(t, srv, true, 2)
	if len(seconds) != 2 || seconds[0] != 2.5 || seconds[1] != 1.25 {
		t.Errorf("billed seconds = %v, want [2.5 1.25]", seconds)
	}
	if len(tokens) != 0 {
		t.Errorf("token usage reports = %v, want none for zero counts", tokens)
	}
}

// TestBillableAudioSecondsOff checks nothing is reported while usage metrics
// are off, and a response without billed audio reports nothing.
func TestBillableAudioSecondsOff(t *testing.T) {
	srv := newFakeRealtime(t, ready(
		`{"type":"response.created"}`,
		`{"type":"response.done","usage":{"billable_audio_seconds":2.5}}`,
	))
	if seconds, _ := usageReports(t, srv, false, 1); len(seconds) != 0 {
		t.Errorf("billed seconds with usage metrics off = %v, want none", seconds)
	}
	srv = newFakeRealtime(t, ready(
		`{"type":"response.created"}`,
		`{"type":"response.done","usage":{"total_tokens":0}}`,
	))
	if seconds, _ := usageReports(t, srv, true, 1); len(seconds) != 0 {
		t.Errorf("billed seconds without billed audio = %v, want none", seconds)
	}
}
