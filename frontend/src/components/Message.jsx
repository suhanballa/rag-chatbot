import React from 'react';

const Message = ({ role, content }) => {
  const isUser = role === 'user';

  return (
    <div className={`message-wrapper ${isUser ? 'user-wrapper' : 'bot-wrapper'}`}>
      <div className="avatar">
        {isUser ? '👤' : '🤖'}
      </div>
      <div className={`message-bubble ${isUser ? 'user-bubble' : 'bot-bubble'}`}>
        <p>{content}</p>
      </div>
    </div>
  );
};

export default Message;
