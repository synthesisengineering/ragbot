'use client';

import { useState, KeyboardEvent } from 'react';

interface ChatInputProps {
  onSend: (message: string) => void;
  disabled?: boolean;
  placeholder?: string;
}

export function ChatInput({ onSend, disabled, placeholder = 'Type a message...' }: ChatInputProps) {
  const [input, setInput] = useState('');

  const handleSend = () => {
    if (input.trim() && !disabled) {
      onSend(input.trim());
      setInput('');
    }
  };

  const handleKeyDown = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      handleSend();
    }
  };

  return (
    <div className="flex gap-2 p-4 border-t border-gray-200 dark:border-gray-700">
      <textarea
        value={input}
        onChange={(e) => setInput(e.target.value)}
        onKeyDown={handleKeyDown}
        placeholder={placeholder}
        disabled={disabled}
        rows={1}
        aria-label="Message composer"
        data-shortcut-target="composer"
        className="min-h-11 min-w-0 flex-1 resize-none rounded-lg border border-gray-300 dark:border-gray-600
                   bg-white dark:bg-gray-800 px-4 py-2
                   focus:outline-none focus:ring-2 focus:ring-accent
                   disabled:opacity-50 disabled:cursor-not-allowed"
      />
      <button
        onClick={handleSend}
        disabled={disabled || !input.trim()}
        className="min-h-11 px-4 py-2 bg-accent text-white dark:bg-[#ffaf80] dark:text-[#241b2f] rounded-lg
                   hover:bg-accent-dark dark:hover:bg-[#ffbf99] focus-visible:outline-3 focus-visible:outline-offset-2 focus-visible:outline-[#5442aa] dark:focus-visible:outline-[#bdadff] disabled:opacity-50 disabled:cursor-not-allowed
                   transition-colors"
      >
        Send
      </button>
    </div>
  );
}
