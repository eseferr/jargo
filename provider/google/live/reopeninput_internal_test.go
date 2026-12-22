package live

import (
	"bytes"
	"io"
	"testing"

	"github.com/gojargo/jargo/frames"
	"github.com/gojargo/jargo/processor"
)

// These cover the user's input while the session is not taking it: before the
// first conversation is seeded, while the session is opened again for it, and
// while a lost one is opened again. The Live API closes a session that is sent
// an activity end without a start, and words spoken meanwhile are not to be
// lost.

// sessionKinds are the realtime inputs each session received, in order, a
// session starting with its setup.
func (r *recordingSession) sessionKinds() [][]string {
	r.mu.Lock()
	defer r.mu.Unlock()
	var out [][]string
	for _, m := range r.received {
		if _, ok := m["setup"]; ok {
			out = append(out, []string{})
			continue
		}
		in, ok := m["realtimeInput"].(map[string]any)
		if !ok || len(out) == 0 {
			continue
		}
		last := &out[len(out)-1]
		switch {
		case in["audio"] != nil:
			*last = append(*last, "audio")
		case in["activityStart"] != nil:
			*last = append(*last, "activity_start")
		case in["activityEnd"] != nil:
			*last = append(*last, "activity_end")
		}
	}
	return out
}

// lastSessionKinds are the realtime inputs the latest session received.
func (r *recordingSession) lastSessionKinds() []string {
	all := r.sessionKinds()
	if len(all) == 0 {
		return nil
	}
	return all[len(all)-1]
}

// paired reports whether every activity end follows a start, in each session.
func paired(sessions [][]string) bool {
	for _, kinds := range sessions {
		open := false
		for _, k := range kinds {
			switch k {
			case "activity_start":
				if open {
					return false
				}
				open = true
			case "activity_end":
				if !open {
					return false
				}
				open = false
			}
		}
	}
	return true
}

// waitingService is a service with server-side detection off, on a session
// opened but not seeded yet, so it does not take input.
func waitingService(t *testing.T) (*LLMService, *recordingSession) {
	t.Helper()
	srv := newRecordingSession(t)
	off := true
	s := New(Config{APIKey: "k", BaseURL: wsURL(srv), VAD: &VADParams{Disabled: &off}})
	runningLive(t, s)
	waitFor(t, "the session to be set up", s.ready.Load)
	return s, srv
}

// withTool is a first conversation that brings a tool, so the session is opened
// again, afresh, for it.
func withTool() *frames.LLMContext {
	convo := greeting()
	convo.SetTools([]frames.Tool{sampleTool("lookup")})
	return convo
}

// A turn the user starts before the session takes input and ends after it is
// sent whole to the session the conversation opened: started, with the audio
// spoken meanwhile, and ended.
func TestATurnStartedBeforeTheSessionTakesInputIsSentWhole(t *testing.T) {
	s, srv := waitingService(t)
	ctx := t.Context()

	s.handleUserStartedSpeaking(ctx)
	s.sendAudio(ctx, []byte{0x01, 0x02}, 16000, 1)
	s.handleContext(ctx, withTool(), processor.Downstream)
	waitFor(t, "the session to take input", s.readyForInput.Load)
	s.sendAudio(ctx, []byte{0x03, 0x04}, 16000, 1)
	s.handleUserStoppedSpeaking(ctx)
	settle()

	if got := srv.lastSessionKinds(); !equalKinds(got, "activity_start", "audio", "audio", "activity_end") {
		t.Errorf("the session got %v, want the turn started, its audio and its end", got)
	}
	if !paired(srv.sessionKinds()) {
		t.Errorf("sessions got %v, want every activity end after a start", srv.sessionKinds())
	}
	audio := srv.audioPayloads(t)
	if len(audio) != 2 || !bytes.Equal(audio[0], []byte{0x01, 0x02}) || !bytes.Equal(audio[1], []byte{0x03, 0x04}) {
		t.Errorf("audio = %x, want what was said before the session took input, then the rest", audio)
	}
}

// A turn the user starts and ends before the session takes input is sent to it
// once it does, rather than lost.
func TestATurnEndedBeforeTheSessionTakesInputIsSentOnceItDoes(t *testing.T) {
	s, srv := waitingService(t)
	ctx := t.Context()

	s.sendAudio(ctx, []byte{0x00, 0x01}, 16000, 1) // onset, before the turn is detected
	s.handleUserStartedSpeaking(ctx)
	s.sendAudio(ctx, []byte{0x02, 0x03}, 16000, 1)
	s.handleUserStoppedSpeaking(ctx)
	s.sendAudio(ctx, []byte{0x04, 0x05}, 16000, 1) // after the turn: not part of it
	settle()
	if got := srv.lastSessionKinds(); len(got) != 0 {
		t.Fatalf("the session got %v before taking input", got)
	}

	s.handleContext(ctx, withTool(), processor.Downstream)
	waitFor(t, "the session to take input", s.readyForInput.Load)
	settle()

	if got := srv.lastSessionKinds(); !equalKinds(got, "activity_start", "audio", "activity_end") {
		t.Errorf("the session got %v, want the held turn started, its audio and its end", got)
	}
	if audio := srv.audioPayloads(t); len(audio) != 1 || !bytes.Equal(audio[0], []byte{0x00, 0x01, 0x02, 0x03}) {
		t.Errorf("audio = %x, want the turn's onset and its speech", audio)
	}
}

// A turn in progress when the session is lost, its start sent to the lost
// session, is started again on the session opened in its place, whether that
// one is resumed or seeded again.
func TestATurnInProgressWhenTheSessionIsLostIsStartedAgain(t *testing.T) {
	for name, handle := range map[string]string{"resumed": "handle-1", "seeded again": ""} {
		t.Run(name, func(t *testing.T) {
			s, srv := waitingService(t)
			ctx := t.Context()
			s.handleContext(ctx, greeting(), processor.Downstream)
			waitFor(t, "the session to take input", s.readyForInput.Load)

			s.handleUserStartedSpeaking(ctx)
			s.sendAudio(ctx, []byte{0x01, 0x02}, 16000, 1)
			s.mu.Lock()
			conn := s.conn
			s.resumptionHandle = handle
			s.mu.Unlock()
			s.handleConnectionError(ctx, conn, io.ErrUnexpectedEOF)
			waitFor(t, "the session to take input again", s.readyForInput.Load)
			s.sendAudio(ctx, []byte{0x03, 0x04}, 16000, 1)
			s.handleUserStoppedSpeaking(ctx)
			settle()

			sessions := srv.sessionKinds()
			if len(sessions) != 2 {
				t.Fatalf("sessions = %v, want the lost one and the one opened in its place", sessions)
			}
			if !equalKinds(sessions[1], "activity_start", "audio", "activity_end") {
				t.Errorf("the new session got %v, want the turn started again, its audio and its end", sessions[1])
			}
			if !paired(sessions) {
				t.Errorf("sessions got %v, want every activity end after a start", sessions)
			}
		})
	}
}

// A turn that ends after the session is lost, and before another takes input,
// sends no activity end: its start went to the lost session. The turn is sent
// whole once the new session takes input.
func TestATurnEndingWhileTheSessionIsReopenedSendsNoUnpairedEnd(t *testing.T) {
	s, srv := waitingService(t)
	ctx := t.Context()
	s.handleContext(ctx, greeting(), processor.Downstream)
	waitFor(t, "the session to take input", s.readyForInput.Load)

	s.handleUserStartedSpeaking(ctx)
	s.disconnect(ctx)
	s.sendAudio(ctx, []byte{0x01, 0x02}, 16000, 1)
	s.handleUserStoppedSpeaking(ctx)
	if err := s.connect(ctx); err != nil {
		t.Fatalf("connect: %v", err)
	}
	waitFor(t, "the session to take input again", s.readyForInput.Load)
	settle()

	sessions := srv.sessionKinds()
	if !paired(sessions) {
		t.Errorf("sessions got %v, want every activity end after a start", sessions)
	}
	if got := sessions[len(sessions)-1]; !equalKinds(got, "activity_start", "audio", "activity_end") {
		t.Errorf("the new session got %v, want the turn's rest sent whole", got)
	}
}

// What is held while the session does not take input is bounded to the most
// recent heldAudioSecs.
func TestAudioHeldWhileTheSessionDoesNotTakeInputIsBounded(t *testing.T) {
	s, srv := waitingService(t)
	ctx := t.Context()

	s.handleUserStartedSpeaking(ctx)
	second := make([]byte, 16000*2)
	for i := range int(heldAudioSecs) + 3 {
		chunk := bytes.Repeat([]byte{byte(i)}, len(second))
		s.sendAudio(ctx, chunk, 16000, 1)
	}
	s.handleUserStoppedSpeaking(ctx)
	s.handleContext(ctx, withTool(), processor.Downstream)
	waitFor(t, "the session to take input", s.readyForInput.Load)
	settle()

	audio := srv.audioPayloads(t)
	if got, want := totalLen(audio), int(heldAudioSecs)*len(second); got != want {
		t.Fatalf("sent %d bytes, want %d: the most recent %v s", got, want, heldAudioSecs)
	}
	if first := audio[0][0]; first != 3 {
		t.Errorf("the audio starts with second %d, want the oldest dropped and second 3 kept", first)
	}
}

// With server-side detection on, the audio held while the session does not
// take input is streamed once it does, without activity markers.
func TestServerVADSendsTheAudioHeldUntilTheSessionTakesInput(t *testing.T) {
	srv := newRecordingSession(t)
	s := New(Config{APIKey: "k", BaseURL: wsURL(srv)})
	runningLive(t, s)
	waitFor(t, "the session to be set up", s.ready.Load)
	ctx := t.Context()

	s.sendAudio(ctx, []byte{0x01, 0x02}, 16000, 1)
	s.handleContext(ctx, withTool(), processor.Downstream)
	waitFor(t, "the session to take input", s.readyForInput.Load)
	settle()

	if got := srv.lastSessionKinds(); !equalKinds(got, "audio") {
		t.Errorf("the session got %v, want the held audio and no markers", got)
	}
}
