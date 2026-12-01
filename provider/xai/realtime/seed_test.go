package realtime_test

import (
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/coder/websocket"
	"github.com/gojargo/jargo/frames"
	"github.com/gojargo/jargo/provider/xai/realtime"
)

// itemTexts lists the text of every conversation item the client created, with
// its role, in order.
func itemTexts(msgs []map[string]any) []string {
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

// countType counts the client messages of type want.
func countType(msgs []map[string]any, want string) int {
	n := 0
	for _, m := range msgs {
		if m["type"] == want {
			n++
		}
	}
	return n
}

// TestFirstConversationSeedsAndAnswers checks the first conversation's user and
// assistant messages go into the session once it is ready, and that a
// conversation ending on a user message is answered: the bot speaks first.
func TestFirstConversationSeedsAndAnswers(t *testing.T) {
	srv := newFakeRealtime(t, ready())
	convo := frames.NewLLMContext("system prompt")
	convo.AddUserMessage("Greet the caller.")

	task, done, _ := run(t, realtime.Config{APIKey: "k", BaseURL: srv.wsURL()})
	task.QueueFrame(frames.NewLLMContextFrame(convo))

	srv.awaitMessage(t, "response.create")
	got := itemTexts(srv.messages())
	if len(got) != 1 || got[0] != "user: Greet the caller." {
		t.Errorf("seeded items = %v, want the user message only (the system prompt is the session's instructions)", got)
	}
	// A conversation reported again is not seeded a second time.
	task.QueueFrame(frames.NewLLMContextFrame(convo))
	time.Sleep(200 * time.Millisecond)
	if n := len(itemTexts(srv.messages())); n != 1 {
		t.Errorf("items after the conversation came again = %d, want 1", n)
	}

	task.StopWhenDone()
	<-done
}

// TestFirstConversationSeedsWithoutAnswer checks the session is seeded but not
// answered when InferenceOnContextInitialization is false, and when the
// conversation ends on the assistant's message.
func TestFirstConversationSeedsWithoutAnswer(t *testing.T) {
	off := false
	for name, tc := range map[string]struct {
		cfg   *bool
		convo func() *frames.LLMContext
	}{
		"turned off": {&off, func() *frames.LLMContext {
			c := frames.NewLLMContext("")
			c.AddUserMessage("Hello")
			return c
		}},
		"ends on the assistant": {nil, func() *frames.LLMContext {
			c := frames.NewLLMContext("")
			c.AddUserMessage("Hello")
			c.AddAssistantMessage("Hi, how can I help?")
			return c
		}},
	} {
		t.Run(name, func(t *testing.T) {
			srv := newFakeRealtime(t, ready())
			task, done, _ := run(t, realtime.Config{
				APIKey: "k", BaseURL: srv.wsURL(),
				InferenceOnContextInitialization: tc.cfg,
			})
			task.QueueFrame(frames.NewLLMContextFrame(tc.convo()))

			srv.awaitMessage(t, "conversation.item.create")
			time.Sleep(200 * time.Millisecond)
			if n := countType(srv.messages(), "response.create"); n != 0 {
				t.Errorf("response.create sent %d times, want none", n)
			}
			task.StopWhenDone()
			<-done
		})
	}
}

// TestSeedWaitsForSessionReady checks nothing is seeded before the server
// acknowledges the session configuration: items sent earlier would be read
// against a session that is not settled.
func TestSeedWaitsForSessionReady(t *testing.T) {
	srv := newFakeRealtime(t, []string{`{"type":"conversation.created"}`})
	convo := frames.NewLLMContext("")
	convo.AddUserMessage("Greet the caller.")

	task, done, _ := run(t, realtime.Config{APIKey: "k", BaseURL: srv.wsURL()})
	task.QueueFrame(frames.NewLLMContextFrame(convo))

	srv.awaitMessage(t, "session.update")
	time.Sleep(200 * time.Millisecond)
	if got := itemTexts(srv.messages()); len(got) != 0 {
		t.Errorf("seeded before the session was ready: %v", got)
	}
	task.StopWhenDone()
	<-done
}

// TestConnectionLostIsReported checks a connection the server closes while the
// session is open is reported as an error, since nothing opens it again.
func TestConnectionLostIsReported(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		c, err := websocket.Accept(w, r, &websocket.AcceptOptions{InsecureSkipVerify: true})
		if err != nil {
			return
		}
		ctx := r.Context()
		_ = c.Write(ctx, websocket.MessageText, []byte(`{"type":"conversation.created"}`))
		_ = c.Write(ctx, websocket.MessageText, []byte(`{"type":"session.updated"}`))
		_ = c.Close(websocket.StatusGoingAway, "bye")
	}))
	t.Cleanup(srv.Close)

	task, done, got := run(t, realtime.Config{
		APIKey:  "k",
		BaseURL: "ws" + strings.TrimPrefix(srv.URL, "http"),
	})
	waitFor(t, func() bool {
		for _, f := range got() {
			if ef, ok := f.(*frames.ErrorFrame); ok && strings.Contains(ef.Error, "connection lost") {
				return !ef.Fatal
			}
		}
		return false
	})
	task.StopWhenDone()
	<-done
}

// TestStopIsNotALostConnection checks ending the pipeline, which closes the
// connection, reports no error.
func TestStopIsNotALostConnection(t *testing.T) {
	srv := newFakeRealtime(t, ready())
	task, done, got := run(t, realtime.Config{APIKey: "k", BaseURL: srv.wsURL()})
	srv.awaitMessage(t, "session.update")
	task.StopWhenDone()
	select {
	case <-done:
	case <-time.After(3 * time.Second):
		t.Fatal("the pipeline did not stop")
	}
	for _, f := range got() {
		if ef, ok := f.(*frames.ErrorFrame); ok {
			t.Errorf("error on a stop: %q", ef.Error)
		}
	}
}
