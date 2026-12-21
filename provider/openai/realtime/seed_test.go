package realtime_test

import (
	"context"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/coder/websocket"
	"github.com/gojargo/jargo/frames"
	"github.com/gojargo/jargo/provider/openai/realtime"
)

// createdTexts lists the text of every conversation item the client created,
// with its role, in order.
func createdTexts(msgs []map[string]any) []string {
	var out []string
	for _, m := range msgs {
		if m["type"] != "conversation.item.create" {
			continue
		}
		item, _ := m["item"].(map[string]any)
		content, _ := item["content"].([]any)
		for _, c := range content {
			part, _ := c.(map[string]any)
			role, _ := item["role"].(string)
			text, _ := part["text"].(string)
			out = append(out, role+": "+text)
		}
	}
	return out
}

// countSent counts the client messages of type want.
func countSent(msgs []map[string]any, want string) int {
	n := 0
	for _, m := range msgs {
		if m["type"] == want {
			n++
		}
	}
	return n
}

// greeting is a first conversation that asks the bot to speak first.
func greeting() *frames.LLMContext {
	convo := frames.NewLLMContext("system prompt")
	convo.AddUserMessage("Greet the caller.")
	return convo
}

// TestFirstConversationAnsweredByDefault checks the bot speaks first when
// InferenceOnContextInitialization is not set: the conversation is seeded and
// a response asked for.
func TestFirstConversationAnsweredByDefault(t *testing.T) {
	srv := newScriptedRealtime(t, nil)
	task, done, _ := runRealtimeWith(t, realtime.Config{APIKey: "k", BaseURL: srv.wsURL()}, false)
	task.QueueFrame(frames.NewLLMContextFrame(greeting()))

	srv.awaitMessage(t, "response.create")
	if got := createdTexts(srv.messages()); len(got) != 1 || got[0] != "user: Greet the caller." {
		t.Errorf("seeded items = %v, want the user message", got)
	}

	task.StopWhenDone()
	<-done
}

// TestFirstConversationSeededWithoutAnswer checks the session takes the first
// conversation in and waits for the user when InferenceOnContextInitialization
// is false: its items and the session's configuration are sent, no response is
// asked for, and the conversation is not seeded again by a later response.
func TestFirstConversationSeededWithoutAnswer(t *testing.T) {
	srv := newScriptedRealtime(t, nil)
	off := false
	task, done, _ := runRealtimeWith(t, realtime.Config{
		APIKey: "k", BaseURL: srv.wsURL(), InferenceOnContextInitialization: &off,
	}, false)
	task.QueueFrame(frames.NewLLMContextFrame(greeting()))

	srv.awaitMessage(t, "conversation.item.create")
	time.Sleep(200 * time.Millisecond)
	msgs := srv.messages()
	if got := createdTexts(msgs); len(got) != 1 || got[0] != "user: Greet the caller." {
		t.Errorf("seeded items = %v, want the user message", got)
	}
	if n := countSent(msgs, "response.create"); n != 0 {
		t.Errorf("response.create sent %d times, want none", n)
	}
	if n := countSent(msgs, "session.update"); n < 2 {
		t.Errorf("session.update sent %d times, want the first and one with the conversation", n)
	}

	// The conversation reported again, as the assistant aggregator does after a
	// turn, asks nothing of the session and seeds nothing again.
	task.QueueFrame(frames.NewLLMContextFrame(greeting()))
	time.Sleep(200 * time.Millisecond)
	if n := len(createdTexts(srv.messages())); n != 1 {
		t.Errorf("items after the conversation came again = %d, want 1", n)
	}

	task.StopWhenDone()
	<-done
}

// TestLostConnectionIsReported checks a connection the server drops while the
// session is open is reported as a non-fatal error, rather than leaving the
// pipeline running with no model.
func TestLostConnectionIsReported(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		c, err := websocket.Accept(w, r, &websocket.AcceptOptions{InsecureSkipVerify: true})
		if err != nil {
			return
		}
		_ = c.Write(r.Context(), websocket.MessageText, []byte(`{"type":"session.created","event_id":"ev_0","session":{}}`))
		time.Sleep(100 * time.Millisecond)
		_ = c.Close(websocket.StatusGoingAway, "bye")
	}))
	t.Cleanup(srv.Close)

	task, done, collected := runRealtimeWith(t, realtime.Config{
		APIKey: "k", BaseURL: "ws" + strings.TrimPrefix(srv.URL, "http"),
	}, true)
	deadline := time.Now().Add(3 * time.Second)
	var lost *frames.ErrorFrame
	for lost == nil && time.Now().Before(deadline) {
		for _, f := range collected() {
			if ef, ok := f.(*frames.ErrorFrame); ok && strings.HasPrefix(ef.Error, "openai realtime connection lost") {
				lost = ef
			}
		}
		time.Sleep(10 * time.Millisecond)
	}
	switch {
	case lost == nil:
		t.Fatal("no lost connection error was reported")
	case lost.Fatal:
		t.Error("the lost connection error is fatal, want non-fatal")
	}

	task.Cancel(context.Background(), "test done")
	<-done
}
