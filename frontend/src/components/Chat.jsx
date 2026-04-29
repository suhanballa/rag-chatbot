import React, { useState, useRef, useEffect } from 'react';
import Message from './Message';
import InputBox from './InputBox';
import { sendMessageToAPI } from '../services/api';

const Chat = () => {
  const [messages, setMessages] = useState([]);
  const [isLoading, setIsLoading] = useState(false);
  const messagesEndRef = useRef(null);

  // Auto-scroll to bottom when messages change
  const scrollToBottom = () => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  };

  useEffect(() => {
    scrollToBottom();
  }, [messages, isLoading]);

  const handleSendMessage = async (text) => {
    // Add user message immediately
    const userMessage = { role: 'user', content: text };
    
    // Create the history payload matching the FastAPI backend schema
    const historyPayload = messages.map(msg => ({
      role: msg.role,
      content: msg.content
    }));

    setMessages(prev => [...prev, userMessage]);
    setIsLoading(true);

    try {
      // Call the API service
      const responseData = await sendMessageToAPI(text, historyPayload);
      
      // Add the bot's response
      const botMessage = {
        role: 'assistant',
        content: responseData.answer
      };
      setMessages(prev => [...prev, botMessage]);
    } catch (error) {
      setMessages(prev => [
        ...prev, 
        { role: 'assistant', content: '⚠️ Sorry, there was an error connecting to the server.' }
      ]);
    } finally {
      setIsLoading(false);
    }
  };

  return (
    <div className="chat-container">
      <div className="chat-header">
        <h1>Company Knowledge Assistant</h1>
      </div>
      
      <div className="messages-container">
        {messages.length === 0 ? (
          <div className="empty-state">
            <h2>How can I help you today?</h2>
            <p>Ask a question about our company policies, products, or procedures.</p>
          </div>
        ) : (
          messages.map((msg, idx) => (
            <Message key={idx} role={msg.role} content={msg.content} />
          ))
        )}
        
        {isLoading && (
          <div className="message-wrapper bot-wrapper">
            <div className="avatar">🤖</div>
            <div className="message-bubble bot-bubble loading">
              <span className="dot"></span>
              <span className="dot"></span>
              <span className="dot"></span>
            </div>
          </div>
        )}
        <div ref={messagesEndRef} />
      </div>

      <InputBox onSend={handleSendMessage} disabled={isLoading} />
    </div>
  );
};

export default Chat;
