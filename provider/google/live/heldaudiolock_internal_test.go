package live

import (
	"context"
	"testing"
	"time"
)

// Sending the held audio waits for the network with inputMu held and the loop
// let go. The user's next audio, arriving meanwhile on the input task, has to
// wait for the lock without holding the loop: the holder needs the loop back to
// finish.
func TestAudioArrivingWhileTheHeldAudioIsSentDoesNotStopTheSession(t *testing.T) {
	srv := newRecordingSession(t)
	s := New(Config{APIKey: "k", BaseURL: wsURL(srv)})
	runningLive(t, s)
	// A session whose loop is held never ends, so failing the test would hang in
	// its cleanup: the run is stopped instead.
	stuck := time.AfterFunc(5*time.Second, func() {
		//nolint:forbidigo // see above
		panic("the session stopped: a task waits for inputMu holding the loop")
	})
	defer stuck.Stop()

	const rate = 16000
	onLoop(s, func() { s.sendAudio(t.Context(), make([]byte, 5*2*rate), rate, 1) })
	done := make(chan struct{}, 2)
	onLoop(s, func() {
		s.CreateTask(context.Background(), "ready", func(ctx context.Context) {
			s.markReadyForInput(ctx)
			done <- struct{}{}
		})
		s.CreateTask(context.Background(), "input", func(ctx context.Context) {
			s.sendAudio(ctx, make([]byte, rate/50*2), rate, 1)
			done <- struct{}{}
		})
	})
	<-done
	<-done
}
