import { useState, useRef, useEffect } from 'react';
import ReactMarkdown from 'react-markdown';

const API_URL = 'http://localhost:8000';

function ChatMessage({ message }) {
  const [showContext, setShowContext] = useState(false);

  return (
    <div className={`message ${message.role}`}>
      <div className="avatar" style={message.role === 'assistant' ? { background: 'transparent', border: 'none' } : {}}>
        {message.role === 'user' ? '👤' : <img src="/robot-logo.png" alt="Robot Logo" style={{ width: '100%', height: '100%', objectFit: 'contain' }} />}
      </div>
      <div className="bubble">
        <ReactMarkdown>{message.content}</ReactMarkdown>
        {message.role === 'assistant' && (
          <div className="context-toggle">
            {message.retrievalUsed === false ? (
              <span className="retrieval-badge skipped">⚡ Answered from history</span>
            ) : message.context ? (
              <>
                <button onClick={() => setShowContext(!showContext)}>
                  {showContext ? '▾ Hide' : '▸ Show'} retrieved context
                </button>
                {showContext && (
                  <div className="context-content">{message.context}</div>
                )}
              </>
            ) : null}
          </div>
        )}
      </div>
    </div>
  );
}

function TypingIndicator() {
  return (
    <div className="message assistant" style={{ animation: 'msg-in 0.3s ease-out' }}>
      <div className="avatar" style={{ background: 'transparent', border: 'none' }}>
        <img src="/robot-logo.png" alt="Robot Logo" style={{ width: '100%', height: '100%', objectFit: 'contain' }} />
      </div>
      <div className="bubble" style={{ padding: '16px 20px', minWidth: '70px', display: 'flex', alignItems: 'center', justifyContent: 'center' }}>
        <div className="typing-indicator" style={{ padding: 0, margin: 0, gap: '6px', display: 'flex' }}>
          <div className="dot" style={{ width: '8px', height: '8px', minWidth: '8px', backgroundColor: '#a855f7', borderRadius: '50%', flexShrink: 0 }}></div>
          <div className="dot" style={{ width: '8px', height: '8px', minWidth: '8px', backgroundColor: '#a855f7', borderRadius: '50%', flexShrink: 0 }}></div>
          <div className="dot" style={{ width: '8px', height: '8px', minWidth: '8px', backgroundColor: '#a855f7', borderRadius: '50%', flexShrink: 0 }}></div>
        </div>
      </div>
    </div>
  );
}

export default function App() {
  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState('');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');
  const messagesEndRef = useRef(null);

  const scrollToBottom = () => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  };

  useEffect(() => {
    // Only auto-scroll to the absolute bottom when a query is loading (to show the typing indicator).
    // When the AI finishes and appends a massive response, DO NOT auto-scroll,
    // so the viewport naturally stays focused on the top/start of the AI's answer!
    if (loading) {
      scrollToBottom();
    }
  }, [messages, loading]);

  // Auto-dismiss error toast
  useEffect(() => {
    if (error) {
      const t = setTimeout(() => setError(''), 5000);
      return () => clearTimeout(t);
    }
  }, [error]);

  const sendQuestion = async (question) => {
    if (!question.trim() || loading) return;

    const userMsg = { role: 'user', content: question.trim() };
    const updatedMessages = [...messages, userMsg];
    setMessages(updatedMessages);
    setInput('');
    setLoading(true);
    setError('');

    // Send last 6 messages (≈ 3 user/assistant pairs) as chat history
    const recentHistory = updatedMessages
      .slice(-6)
      .map(({ role, content }) => ({ role, content }));

    try {
      const res = await fetch(`${API_URL}/chat`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          question: question.trim(),
          chat_history: recentHistory,
        }),
      });

      if (!res.ok) throw new Error(`Server error: ${res.status}`);

      const data = await res.json();
      
      // Map the array of sources into a string for the context block
      const contextString = data.sources && data.sources.length > 0 
        ? data.sources.map(src => `[Source: ${src.source}, Page ${src.page}]\n${src.snippet}`).join('\n\n')
        : null;

      const aiMsg = {
        role: 'assistant',
        content: data.answer,
        context: contextString,
        retrievalUsed: true,
      };
      setMessages((prev) => [...prev, aiMsg]);
    } catch (err) {
      setError(err.message || 'Failed to get a response');
    } finally {
      setLoading(false);
    }
  };

  const handleSubmit = (e) => {
    e.preventDefault();
    sendQuestion(input);
  };

  const clearChat = () => {
    setMessages([]);
  };

  return (
    <div className="app">
      {/* ── Header ─────────────────────── */}
      <header className="header glass-panel">
        <div className="header-title">
          <div className="logo">
            <img src="/robot-logo.png" alt="Robot Logo" style={{ width: '100%', height: '100%', objectFit: 'contain' }} />
          </div>
          <div>
            <h1>Document RAG <span className="sub-icons">📄 🗃️</span></h1>
            <p>Ask questions about your ingested documents</p>
          </div>
        </div>
        <div className="header-actions">
          <button
            className="btn-icon"
            title="Clear chat"
            onClick={clearChat}
          >
            <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><path d="M3 6h18"></path><path d="M19 6v14c0 1-1 2-2 2H7c-1 0-2-1-2-2V6"></path><path d="M8 6V4c0-1 1-2 2-2h4c1 0 2 1 2 2v2"></path></svg>
          </button>
        </div>
      </header>

      {/* ── Messages ───────────────────── */}
      <div className="messages">
        {messages.length === 0 ? (
          <div className="empty-state">
            <div className="big-bubble-icon">💬</div>
            <h2>Start a C<span className="red-dot">o</span>nversation</h2>
            <p>
              Ask any question about your ingested documents and get
              context-aware answers powered by AI.
            </p>
            <div className="suggestion-chips">
              <button className="chip" onClick={() => sendQuestion("Summarize doc key points")}>
                📄 Summarize doc key points
              </button>
              <button className="chip" onClick={() => sendQuestion("Check data inconsistencies")}>
                ⚠️ Check data inconsistencies
              </button>
              <button className="chip" onClick={() => sendQuestion("Compare doc sections")}>
                ⚖️ Compare doc sections
              </button>
            </div>
          </div>
        ) : (
          <>
            {messages.map((msg, i) => (
              <ChatMessage key={i} message={msg} />
            ))}
            {loading && <TypingIndicator />}
            <div ref={messagesEndRef} />
          </>
        )}
      </div>

      {/* ── Input ──────────────────────── */}
      <div className="input-area-container">
        <form className="input-glass-pill" onSubmit={handleSubmit}>
          <input
            type="text"
            placeholder="Ask a question about your documents..."
            value={input}
            onChange={(e) => setInput(e.target.value)}
            disabled={loading}
            autoFocus
          />
          <button
            type="submit"
            className="send-btn"
            disabled={!input.trim() || loading}
            title="Send"
          >
            <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><line x1="22" y1="2" x2="11" y2="13"></line><polygon points="22 2 15 22 11 13 2 9 22 2"></polygon></svg>
          </button>
        </form>
        <div className="input-status-row">
           <div className="glowing-dot"></div>
           <span className="status-text">AI is listening</span>
        </div>
      </div>

      {/* ── Error Toast ────────────────── */}
      {error && <div className="error-toast">⚠️ {error}</div>}
    </div>
  );
}
