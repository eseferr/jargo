package realtime_test

import (
	"encoding/base64"
	"fmt"
	"testing"

	"github.com/gojargo/jargo/frames"
	"github.com/gojargo/jargo/provider/xai/realtime"
)

// responseFrames names, in order, the frames that bracket and carry a response:
// its start and end, its speech start and stop, and the text of its transcript.
func responseFrames(fs []frames.Frame) []string {
	var out []string
	for _, f := range fs {
		switch fr := f.(type) {
		case *frames.LLMFullResponseStartFrame:
			out = append(out, "start")
		case *frames.LLMFullResponseEndFrame:
			out = append(out, "end")
		case *frames.TTSStartedFrame:
			out = append(out, "tts-start")
		case *frames.TTSStoppedFrame:
			out = append(out, "tts-stop")
		case *frames.TTSTextFrame:
			out = append(out, "tts-text:"+fr.Text)
		case *frames.LLMTextFrame:
			out = append(out, fmt.Sprintf("llm-text:%s:%v", fr.Text, fr.AppendToContext))
		}
	}
	return out
}

// TestResponseIsBracketed checks a spoken response reaches the pipeline the way
// the other realtime services send one: opened with an LLMFullResponseStartFrame
// and a TTSStartedFrame at its first audio, its transcript as TTS text (kept out
// of the conversation as LLM text), and closed once at response.done.
func TestResponseIsBracketed(t *testing.T) {
	audio := base64.StdEncoding.EncodeToString([]byte{1, 2, 3, 4})
	srv := newFakeRealtime(t, ready(
		`{"type":"response.created"}`,
		`{"type":"response.output_audio.delta","item_id":"i1","content_index":0,"delta":"`+audio+`"}`,
		`{"type":"response.output_audio_transcript.delta","delta":"Merhaba"}`,
		`{"type":"response.output_audio.delta","item_id":"i1","content_index":0,"delta":"`+audio+`"}`,
		`{"type":"response.done"}`,
	))
	task, done, collected := runCollecting(t, realtime.Config{APIKey: "k", BaseURL: srv.wsURL()}, false)
	waitFor(t, func() bool { return hasFrame[*frames.LLMFullResponseEndFrame](collected()) })
	task.StopWhenDone()
	<-done

	got := fmt.Sprint(responseFrames(collected()))
	want := "[start tts-start llm-text:Merhaba:false tts-text:Merhaba tts-stop end]"
	if got != want {
		t.Errorf("response frames = %s, want %s", got, want)
	}
}

// TestInterruptedResponseClosesOnce checks a response the user interrupts is
// closed at the interruption, and its response.done closes nothing again.
func TestInterruptedResponseClosesOnce(t *testing.T) {
	srv := newFakeRealtime(t, playing())
	task, done, collected := runCollecting(t, realtime.Config{APIKey: "k", BaseURL: srv.wsURL()}, false)
	waitFor(t, func() bool { return hasFrame[*frames.TTSStartedFrame](collected()) })
	task.QueueFrame(frames.NewInterruptionFrame())
	waitFor(t, func() bool { return hasFrame[*frames.LLMFullResponseEndFrame](collected()) })
	task.StopWhenDone()
	<-done

	ends, stops := 0, 0
	for _, f := range collected() {
		switch f.(type) {
		case *frames.LLMFullResponseEndFrame:
			ends++
		case *frames.TTSStoppedFrame:
			stops++
		}
	}
	if ends != 1 || stops != 1 {
		t.Errorf("response ends %d, speech stops %d, want one each", ends, stops)
	}
}

// TestTextResponseIsBracketed checks a response in the text modality is opened
// and closed too, without speech frames.
func TestTextResponseIsBracketed(t *testing.T) {
	srv := newFakeRealtime(t, ready(
		`{"type":"response.created"}`,
		`{"type":"response.output_text.delta","delta":"tamam"}`,
		`{"type":"response.done"}`,
	))
	task, done, collected := runCollecting(t, realtime.Config{APIKey: "k", BaseURL: srv.wsURL()}, false)
	waitFor(t, func() bool { return hasFrame[*frames.LLMFullResponseEndFrame](collected()) })
	task.StopWhenDone()
	<-done

	if got := fmt.Sprint(responseFrames(collected())); got != "[start llm-text:tamam:true end]" {
		t.Errorf("response frames = %s", got)
	}
}
