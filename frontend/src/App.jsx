import { useState, useRef, useEffect } from 'react'
import './App.css'

const API_BASE = import.meta.env.VITE_API_BASE ?? ''

async function parseResponse(res) {
  const text = await res.text()
  try {
    return JSON.parse(text)
  } catch {
    return { detail: text || `HTTP ${res.status}` }
  }
}

function EvalBadge({ label, score }) {
  const color = score >= 4 ? 'var(--success)' : score === 3 ? '#fbbf24' : 'var(--error-text)'
  return (
    <span className="eval-badge" style={{ color, borderColor: color }}>
      {label}: {score}/5
    </span>
  )
}

export default function App() {
  const [messages, setMessages] = useState([])
  const [question, setQuestion] = useState('')
  const [isAsking, setIsAsking] = useState(false)
  const [isUploading, setIsUploading] = useState(false)
  const [documents, setDocuments] = useState([])
  const [sources, setSources] = useState([])
  const [error, setError] = useState(null)
  const [isSidebarOpen, setIsSidebarOpen] = useState(true)
  const [conversationHistory, setConversationHistory] = useState([])
  const fileInputRef = useRef(null)
  const chatEndRef = useRef(null)

  useEffect(() => {
    chatEndRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages, isAsking])

  const fetchDocuments = async () => {
    try {
      const res = await fetch(`${API_BASE}/documents`)
      const data = await res.json()
      setDocuments(data.documents || [])
    } catch {
      // silently ignore — documents panel will show empty
    }
  }

  useEffect(() => { fetchDocuments() }, [])

  const handleUpload = async (e) => {
    const file = e.target.files[0]
    if (!file) return

    setIsUploading(true)
    setError(null)

    const formData = new FormData()
    formData.append('file', file)

    try {
      const res = await fetch(`${API_BASE}/upload`, { method: 'POST', body: formData })
      const data = await parseResponse(res)
      if (!res.ok) throw new Error(data.detail || 'Upload failed')
      await fetchDocuments()
    } catch (err) {
      setError(err.message)
    } finally {
      setIsUploading(false)
      fileInputRef.current.value = ''
    }
  }

  const handleDeleteDoc = async (name) => {
    try {
      const res = await fetch(`${API_BASE}/documents/${encodeURIComponent(name)}`, { method: 'DELETE' })
      if (!res.ok) {
        const data = await parseResponse(res)
        throw new Error(data.detail || 'Delete failed')
      }
      await fetchDocuments()
    } catch (err) {
      setError(err.message)
    }
  }

  const handleEval = async (msgId) => {
    const msgIndex = messages.findIndex((m) => m.id === msgId)
    if (msgIndex === -1) return
    const msg = messages[msgIndex]

    const userMsg = [...messages.slice(0, msgIndex)].reverse().find((m) => m.role === 'user')
    if (!userMsg) return

    setMessages((prev) =>
      prev.map((m) => (m.id === msgId ? { ...m, evalLoading: true } : m))
    )

    try {
      const res = await fetch(`${API_BASE}/eval`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          question: userMsg.content,
          answer: msg.content,
          sources: msg.sources || [],
        }),
      })
      const data = await parseResponse(res)
      if (!res.ok) throw new Error(data.detail || 'Eval failed')

      setMessages((prev) =>
        prev.map((m) =>
          m.id === msgId ? { ...m, evalScores: data, evalLoading: false } : m
        )
      )
    } catch (err) {
      setError(err.message)
      setMessages((prev) =>
        prev.map((m) => (m.id === msgId ? { ...m, evalLoading: false } : m))
      )
    }
  }

  const handleAsk = async () => {
    if (!question.trim() || isAsking) return

    const userQuestion = question.trim()
    const msgId = Date.now()

    setMessages((prev) => [
      ...prev,
      { role: 'user', content: userQuestion },
      { role: 'assistant', content: '', id: msgId, streaming: true, sources: null, evalScores: null, evalLoading: false },
    ])
    setQuestion('')
    setIsAsking(true)
    setError(null)
    setSources([])

    try {
      const res = await fetch(`${API_BASE}/ask`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          question: userQuestion,
          conversation_history: conversationHistory.slice(-6),
        }),
      })

      if (!res.ok) {
        const data = await parseResponse(res)
        throw new Error(data.detail || 'Something went wrong')
      }

      const reader = res.body.getReader()
      const decoder = new TextDecoder()
      let fullAnswer = ''
      let finalSources = []
      let buffer = ''

      while (true) {
        const { done, value } = await reader.read()
        if (done) break

        buffer += decoder.decode(value, { stream: true })
        const lines = buffer.split('\n\n')
        buffer = lines.pop()

        for (const line of lines) {
          if (!line.startsWith('data: ')) continue
          const payload = JSON.parse(line.slice(6))

          if (payload.error) throw new Error(payload.error)

          if (payload.done) {
            finalSources = payload.sources || []
          } else if (payload.token) {
            fullAnswer += payload.token
            setMessages((prev) =>
              prev.map((m) => (m.id === msgId ? { ...m, content: fullAnswer } : m))
            )
          }
        }
      }

      setMessages((prev) =>
        prev.map((m) =>
          m.id === msgId ? { ...m, streaming: false, sources: finalSources } : m
        )
      )
      setSources(finalSources)
      setConversationHistory((prev) => [
        ...prev,
        { role: 'user', content: userQuestion },
        { role: 'assistant', content: fullAnswer },
      ])
    } catch (err) {
      setError(err.message)
      setMessages((prev) =>
        prev.map((m) =>
          m.id === msgId ? { ...m, content: 'Error: ' + err.message, streaming: false } : m
        )
      )
    } finally {
      setIsAsking(false)
    }
  }

  const handleKeyDown = (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault()
      handleAsk()
    }
  }

  const clearChat = () => {
    setMessages([])
    setSources([])
    setError(null)
    setConversationHistory([])
  }

  const hasDocuments = documents.length > 0

  return (
    <div className="app">
      {/* ── Header ── */}
      <header className="header">
        <div className="header-title">
          <button
            className="btn btn-sidebar-toggle"
            onClick={() => setIsSidebarOpen((o) => !o)}
            title={isSidebarOpen ? 'Hide documents' : 'Show documents'}
          >
            {isSidebarOpen ? '◀' : '▶'}
          </button>
          <span className="logo">📄</span>
          <h1>RAG Document Assistant</h1>
        </div>

        <div className="header-actions">
          <input
            type="file"
            accept=".pdf"
            ref={fileInputRef}
            onChange={handleUpload}
            style={{ display: 'none' }}
          />
          <button
            className="btn btn-upload"
            onClick={() => fileInputRef.current.click()}
            disabled={isUploading}
          >
            {isUploading ? '⏳ Indexing…' : '+ Upload PDF'}
          </button>
          {messages.length > 0 && (
            <button className="btn btn-clear" onClick={clearChat}>
              Clear Chat
            </button>
          )}
        </div>
      </header>

      {/* ── Main ── */}
      <main className="main">
        {/* Left sidebar: document library */}
        {isSidebarOpen && (
          <aside className="doc-sidebar">
            <h3 className="sources-title">Documents</h3>
            {documents.length === 0 ? (
              <p className="sidebar-empty">No documents indexed yet.</p>
            ) : (
              documents.map((doc) => (
                <div key={doc.name} className="doc-item">
                  <div className="doc-item-info">
                    <span className="doc-item-name" title={doc.name}>📄 {doc.name}</span>
                    <span className="doc-item-chunks">{doc.chunks} chunks</span>
                  </div>
                  <button
                    className="btn-delete"
                    onClick={() => handleDeleteDoc(doc.name)}
                    title={`Remove ${doc.name}`}
                  >
                    🗑
                  </button>
                </div>
              ))
            )}
          </aside>
        )}

        {/* Centre: chat */}
        <div className="chat-panel">
          {messages.length === 0 && !isUploading && (
            <div className="empty-state">
              <div className="empty-icon">{hasDocuments ? '💬' : '📂'}</div>
              <h2>{hasDocuments ? 'Ready to answer questions' : 'Upload a PDF to get started'}</h2>
              <p>
                {hasDocuments
                  ? `${documents.length} document${documents.length > 1 ? 's' : ''} indexed — ask anything`
                  : 'Your document will be indexed and you can ask questions about it.'}
              </p>
            </div>
          )}

          {isUploading && (
            <div className="empty-state">
              <div className="empty-icon">⚙️</div>
              <h2>Indexing document…</h2>
              <p>Chunking and embedding your PDF. This may take a moment.</p>
            </div>
          )}

          <div className="messages">
            {messages.map((msg, i) => (
              <div key={i} className={`message message-${msg.role}`}>
                <span className="message-avatar">{msg.role === 'user' ? '🧑' : '🤖'}</span>
                <div className="message-bubble-wrap">
                  <div className="message-bubble">
                    {msg.streaming && msg.content === '' ? (
                      <span className="typing">
                        <span className="dot" /><span className="dot" /><span className="dot" />
                      </span>
                    ) : (
                      msg.content
                    )}
                  </div>
                  {msg.role === 'assistant' && !msg.streaming && msg.content && (
                    <div className="eval-area">
                      {!msg.evalScores && (
                        <button
                          className="btn-eval"
                          onClick={() => handleEval(msg.id)}
                          disabled={msg.evalLoading}
                        >
                          {msg.evalLoading ? '⏳ Evaluating…' : '📊 Evaluate'}
                        </button>
                      )}
                      {msg.evalScores && (
                        <div className="eval-card">
                          <EvalBadge label="Faithfulness" score={msg.evalScores.faithfulness} />
                          <EvalBadge label="Ans. Relevance" score={msg.evalScores.answer_relevance} />
                          <EvalBadge label="Ctx. Precision" score={msg.evalScores.context_precision} />
                          <p className="eval-reasoning">{msg.evalScores.reasoning}</p>
                        </div>
                      )}
                    </div>
                  )}
                </div>
              </div>
            ))}
            <div ref={chatEndRef} />
          </div>

          {/* Input */}
          <div className="input-area">
            {error && <div className="error-banner">⚠️ {error}</div>}
            <div className="input-row">
              <textarea
                className="question-input"
                value={question}
                onChange={(e) => setQuestion(e.target.value)}
                onKeyDown={handleKeyDown}
                placeholder={hasDocuments ? 'Ask a question… (Enter to send)' : 'Upload a PDF first'}
                disabled={!hasDocuments || isAsking || isUploading}
                rows={2}
              />
              <button
                className="btn btn-ask"
                onClick={handleAsk}
                disabled={!question.trim() || !hasDocuments || isAsking || isUploading}
              >
                {isAsking ? '⏳' : 'Ask'}
              </button>
            </div>
          </div>
        </div>

        {/* Right: sources panel */}
        {sources.length > 0 && (
          <div className="sources-panel">
            <h3 className="sources-title">Retrieved Sources</h3>
            {sources.map((src, i) => (
              <div key={i} className="source-card">
                <div className="source-meta">
                  <span className="source-file" title={src.source}>📄 {src.source}</span>
                  <span className="source-page">Page {src.page}</span>
                  <span className="source-score">Score {src.score.toFixed(4)}</span>
                </div>
                <p className="source-content">{src.content}</p>
              </div>
            ))}
          </div>
        )}
      </main>
    </div>
  )
}
