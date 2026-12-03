package livekit

import (
	"testing"
	"time"

	"github.com/pion/webrtc/v4"
)

// TestRoundTripTimeBeforeAnyTrack checks a connection with no remote audio
// reports no round trip rather than a zero one.
func TestRoundTripTimeBeforeAnyTrack(t *testing.T) {
	c := &Connection{}
	if rtt, ok := c.RoundTripTime(); ok {
		t.Fatalf("RoundTripTime() = %v, true; want none before a track", rtt)
	}
}

// TestRoundTripTimeMeasuredOnTheConnection checks the round trip ICE measures
// on the connection a remote audio track arrives on is reported once the
// participant is connected.
func TestRoundTripTimeMeasuredOnTheConnection(t *testing.T) {
	conn, sendTrack := connectParticipant(t, func(*webrtc.TrackRemote) {})
	stop := make(chan struct{})
	done := sendTone(t, sendTrack, stop)
	t.Cleanup(func() {
		close(stop)
		<-done
	})

	deadline := time.Now().Add(10 * time.Second)
	for {
		rtt, ok := conn.RoundTripTime()
		if ok {
			if rtt <= 0 || rtt > time.Second {
				t.Fatalf("RoundTripTime() = %v on a loopback connection, want above 0 and under 1 s", rtt)
			}
			return
		}
		if time.Now().After(deadline) {
			t.Fatal("RoundTripTime() reported none within 10 s of connecting")
		}
		time.Sleep(50 * time.Millisecond)
	}
}

// waitRoundTrip waits until conn reports a round trip.
func waitRoundTrip(t *testing.T, conn *Connection) {
	t.Helper()
	deadline := time.Now().Add(10 * time.Second)
	for {
		if _, ok := conn.RoundTripTime(); ok {
			return
		}
		if time.Now().After(deadline) {
			t.Fatal("RoundTripTime() reported none within 10 s of connecting")
		}
		time.Sleep(50 * time.Millisecond)
	}
}

// TestRoundTripTimeFollowsTheSubscription checks the round trip is no longer
// reported once the remote audio track it is read through is unsubscribed, and
// is again once that track is subscribed again.
func TestRoundTripTimeFollowsTheSubscription(t *testing.T) {
	conn, sendTrack := connectParticipant(t, func(*webrtc.TrackRemote) {})
	stop := make(chan struct{})
	done := sendTone(t, sendTrack, stop)
	t.Cleanup(func() {
		close(stop)
		<-done
	})
	waitRoundTrip(t, conn)

	conn.mu.Lock()
	track, receiver := conn.receiverTrack, conn.receiver
	conn.mu.Unlock()

	// Another track going away leaves the measured one in place.
	conn.unsubscribedAudio(&webrtc.TrackRemote{}, "other")
	if _, ok := conn.RoundTripTime(); !ok {
		t.Fatal("RoundTripTime() reported none after another track was unsubscribed")
	}

	conn.unsubscribedAudio(track, "participant")
	if rtt, ok := conn.RoundTripTime(); ok {
		t.Fatalf("RoundTripTime() = %v, true after the track was unsubscribed; want none", rtt)
	}

	conn.subscribedAudio(track, receiver, "participant")
	if _, ok := conn.RoundTripTime(); !ok {
		t.Fatal("RoundTripTime() reported none after the track was subscribed again")
	}
}

// TestRoundTripTimeNewTrackWithoutReceiver checks a newer subscription with no
// receiver replaces the previous receiver instead of leaving it in use.
func TestRoundTripTimeNewTrackWithoutReceiver(t *testing.T) {
	conn, sendTrack := connectParticipant(t, func(*webrtc.TrackRemote) {})
	stop := make(chan struct{})
	done := sendTone(t, sendTrack, stop)
	t.Cleanup(func() {
		close(stop)
		<-done
	})
	waitRoundTrip(t, conn)

	newer := &webrtc.TrackRemote{}
	conn.subscribedAudio(newer, nil, "participant")
	if rtt, ok := conn.RoundTripTime(); ok {
		t.Fatalf("RoundTripTime() = %v, true through the previous track's receiver; want none", rtt)
	}
	// Unsubscribing the newer track clears it too.
	conn.unsubscribedAudio(newer, "participant")
	conn.mu.Lock()
	defer conn.mu.Unlock()
	if conn.receiverTrack != nil || conn.receiver != nil {
		t.Fatal("receiver kept after its track was unsubscribed")
	}
}
