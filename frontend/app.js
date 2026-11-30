const API_BASE = 'http://127.0.0.1:8000';
// Idle cap, not a total one: a streamed run resets it with every event, so it
// only fires when the server has gone genuinely quiet.
const REQUEST_TIMEOUT_MS = 90_000;

let currentThreadId = null;
let isWaitingForApproval = false;
let attachedDocuments = [];

function fetchWithTimeout(url, options = {}) {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), REQUEST_TIMEOUT_MS);
    return fetch(url, { ...options, signal: controller.signal }).finally(() => clearTimeout(timer));
}

async function streamPost(url, body, onEvent) {
    const controller = new AbortController();
    let timer;

    function arm() {
        clearTimeout(timer);
        timer = setTimeout(() => controller.abort(), REQUEST_TIMEOUT_MS);
    }
    arm();

    try {
        const response = await fetch(url, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(body),
            signal: controller.signal,
        });

        if (!response.ok) {
            throw new Error(`HTTP ${response.status}: ${await response.text()}`);
        }

        const reader = response.body.getReader();
        const decoder = new TextDecoder();
        let buffer = '';

        while (true) {
            const { done, value } = await reader.read();
            if (done) break;
            arm();

            buffer += decoder.decode(value, { stream: true });

            let split;
            while ((split = buffer.indexOf('\n\n')) !== -1) {
                const frame = buffer.slice(0, split);
                buffer = buffer.slice(split + 2);

                const payload = frame
                    .split('\n')
                    .filter(line => line.startsWith('data: '))
                    .map(line => line.slice(6))
                    .join('');

                if (!payload || payload === '[DONE]') continue;
                onEvent(JSON.parse(payload));
            }
        }
    } finally {
        clearTimeout(timer);
    }
}

const chatMessages = document.getElementById('chat-messages');
const userInput = document.getElementById('user-input');
const sendBtn = document.getElementById('send-btn');
const hitlMode = document.getElementById('hitl-mode');
const userIdInput = document.getElementById('user-id');
const approvalPanel = document.getElementById('approval-panel');
const approvalContent = document.getElementById('approval-content');
const approvalStatus = document.getElementById('approval-status');
const feedbackInput = document.getElementById('feedback-input');
const approveBtn = document.getElementById('approve-btn');
const rejectBtn = document.getElementById('reject-btn');
const attachedFilesSection = document.getElementById('attached-files');
const attachedChips = document.getElementById('attached-chips');

function escapeHtml(text) {
    return String(text)
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;')
        .replace(/"/g, '&quot;');
}

function inlineMarkdown(line) {
    return line
        .replace(/`([^`]+)`/g, '<code>$1</code>')
        .replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>')
        .replace(/(^|[\s(])\*([^*\n]+)\*/g, '$1<em>$2</em>')
        .replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g,
            '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>')
        .replace(/(?<!["'>])(https?:\/\/[^\s<]+)/g, (url) => {
            const clean = url.replace(/[.,;:!?)]+$/, '');
            return `<a href="${clean}" target="_blank" rel="noopener noreferrer">${clean}</a>${url.slice(clean.length)}`;
        });
}

// Model answers arrive as markdown, so headings, bullets and **bold** would
// otherwise show as raw punctuation. Escaping happens first and every tag is
// built from what is left, so web text quoted back by the model cannot become
// markup.
function renderMarkdown(raw) {
    const lines = escapeHtml(raw || '').split('\n');
    let html = '';
    let list = null;

    const closeList = () => {
        if (list) {
            html += `</${list}>`;
            list = null;
        }
    };

    for (const line of lines) {
        const bullet = /^\s*[-*]\s+(.+)/.exec(line);
        const numbered = /^\s*\d+[.)]\s+(.+)/.exec(line);
        const heading = /^\s*(#{1,4})\s+(.+)/.exec(line);

        if (bullet) {
            if (list !== 'ul') { closeList(); html += '<ul>'; list = 'ul'; }
            html += `<li>${inlineMarkdown(bullet[1])}</li>`;
        } else if (numbered) {
            if (list !== 'ol') { closeList(); html += '<ol>'; list = 'ol'; }
            html += `<li>${inlineMarkdown(numbered[1])}</li>`;
        } else if (heading) {
            closeList();
            html += `<h4>${inlineMarkdown(heading[2])}</h4>`;
        } else if (!line.trim()) {
            closeList();
        } else {
            closeList();
            html += `<p>${inlineMarkdown(line)}</p>`;
        }
    }

    closeList();
    return html;
}

function addMessage(content, type = 'assistant') {
    const messageDiv = document.createElement('div');
    messageDiv.className = `message ${type}`;
    
    const contentDiv = document.createElement('div');
    contentDiv.className = 'message-content';
    
    contentDiv.innerHTML = renderMarkdown(content);
    
    messageDiv.appendChild(contentDiv);
    chatMessages.appendChild(messageDiv);
    chatMessages.scrollTop = chatMessages.scrollHeight;
    
    return messageDiv;
}

function addMessageWithFiles(content, files, type = 'user') {
    const messageDiv = document.createElement('div');
    messageDiv.className = `message ${type}`;
    
    const contentDiv = document.createElement('div');
    contentDiv.className = 'message-content';
    
    // Add file attachments at the top with distinct styling
    if (files && files.length > 0) {
        const filesDiv = document.createElement('div');
        filesDiv.className = 'message-files';
        files.forEach(filename => {
            const fileSpan = document.createElement('span');
            fileSpan.className = 'message-file-chip';
            fileSpan.innerHTML = `<span class="file-icon">📎</span><span class="file-name">${filename}</span>`;
            filesDiv.appendChild(fileSpan);
        });
        contentDiv.appendChild(filesDiv);
    }
    
    // Add message text below files
    const textDiv = document.createElement('div');
    textDiv.className = 'message-text';
    
    let htmlContent = content;
    
    // Parse markdown-style links [text](url) and bare URLs
    const markdownLinkRegex = /\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g;
    htmlContent = htmlContent.replace(markdownLinkRegex, (match, text, url) => {
        return `<a href="${url}" target="_blank" rel="noopener noreferrer">${text}</a>`;
    });
    
    const bareUrlRegex = /(?<!["'>])(https?:\/\/[^\s<]+)/g;
    htmlContent = htmlContent.replace(bareUrlRegex, (url) => {
        const cleanUrl = url.replace(/[.,;:!?)]+$/, '');
        const trailing = url.slice(cleanUrl.length);
        return `<a href="${cleanUrl}" target="_blank" rel="noopener noreferrer">${cleanUrl}</a>${trailing}`;
    });
    
    htmlContent = htmlContent.replace(/\n/g, '<br>');
    textDiv.innerHTML = htmlContent;
    
    contentDiv.appendChild(textDiv);
    messageDiv.appendChild(contentDiv);
    chatMessages.appendChild(messageDiv);
    chatMessages.scrollTop = chatMessages.scrollHeight;
    
    return messageDiv;
}

// One neutral line while the agent works. Which tool ran, what it returned and
// what is being saved afterwards are internals and never reach the screen.
const WAITING_TEXT = 'Searching for your answer...';
let progressAllowed = true;

function addLoadingMessage() {
    const messageDiv = document.createElement('div');
    messageDiv.className = 'message assistant status-message';
    messageDiv.id = 'loading-message';
    
    const contentDiv = document.createElement('div');
    contentDiv.className = 'message-content';
    contentDiv.innerHTML = `<span id="loading-status">${WAITING_TEXT}</span>`;
    
    messageDiv.appendChild(contentDiv);
    chatMessages.appendChild(messageDiv);
    chatMessages.scrollTop = chatMessages.scrollHeight;
}

function removeLoadingMessage() {
    const loadingMsg = document.getElementById('loading-message');
    if (loadingMsg) {
        loadingMsg.remove();
    }
}

function markWorking() {
    if (!progressAllowed) return;
    if (!document.getElementById('loading-status')) {
        addLoadingMessage();
    }
    chatMessages.scrollTop = chatMessages.scrollHeight;
}

function showApprovalPanel(pendingApproval) {
    approvalPanel.classList.remove('hidden');
    approvalStatus.textContent = 'Awaiting your decision';
    feedbackInput.value = '';
    
    let content = '';
    
    if (pendingApproval.pending_node === 'tools') {
        content = '<strong>Action:</strong> Execute tool(s)<br><br>';
        content += '<strong>Tool calls:</strong><br>';
        pendingApproval.tool_calls.forEach(tc => {
            content += `  - ${tc.name}(${JSON.stringify(tc.args)})<br>`;
        });
    } else {
        content = `<strong>Pending node:</strong> ${pendingApproval.pending_node}<br>`;
        content += `<strong>Action:</strong> ${pendingApproval.action}`;
    }
    
    approvalContent.innerHTML = content;
}

function hideApprovalPanel() {
    approvalPanel.classList.add('hidden');
}

async function sendMessage() {
    const message = userInput.value.trim();
    if (!message || isWaitingForApproval) return;
    
    const userId = userIdInput.value.trim() || 'user-123';
    
    // Capture attached files before clearing
    const filesToSend = [...attachedDocuments];
    
    // Clear attached files immediately
    attachedDocuments = [];
    renderAttachedChips();
    
    // Add message with file attachments shown separately
    addMessageWithFiles(message, filesToSend, 'user');
    userInput.value = '';
    sendBtn.disabled = true;
    addLoadingMessage();
    
    try {
        // Always use HITL - it auto-detects based on tool priority
        await startHITLConversation(message, userId);
    } catch (error) {
        removeLoadingMessage();
        if (error.name === 'AbortError') {
            addMessage('No events for 90s, so this run was cancelled. The server may still be working on it.', 'system');
        } else {
            addMessage(`Error: ${error.message}`, 'system');
        }
        console.error('Error:', error);
    } finally {
        sendBtn.disabled = false;
    }
}

async function startNormalConversation(message, userId) {
    const response = await fetchWithTimeout(`${API_BASE}/chat`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
            question: message,
            user_id: userId,
            attached_documents: attachedDocuments.length > 0 ? attachedDocuments : null,
            thread_id: currentThreadId
        })
    });

    if (!response.ok) {
        throw new Error(`HTTP ${response.status}: ${await response.text()}`);
    }

    const data = await response.json();
    removeLoadingMessage();
    addMessage(data.answer, 'assistant');
}

async function runStream(url, body) {
    let candidate = '';
    let typed = '';
    let bubble = null;
    let finalized = false;
    let shown = false;
    let awaiting = null;
    progressAllowed = true;

    function paint(text, streaming) {
        if (!bubble) {
            removeLoadingMessage();
            bubble = addMessage('', 'assistant');
        }
        shown = true;
        finalized = !streaming;
        if (finalized) progressAllowed = false;
        const content = bubble.querySelector('.message-content');
        content.innerHTML = renderMarkdown(text);
        if (streaming) {
            // Inside the last block, so it sits after the final word instead of
            // dropping onto a line of its own.
            const last = content.lastElementChild || content;
            last.insertAdjacentHTML('beforeend', '<span class="caret"></span>');
        }
        chatMessages.scrollTop = chatMessages.scrollHeight;
    }

    // A turn that ends in a tool call can stream words before it decides, and
    // those words are never the reply, so the half-built bubble goes away.
    function discardDraft() {
        if (bubble && !finalized) {
            bubble.remove();
            bubble = null;
            typed = '';
            shown = false;
        }
    }

    await streamPost(url, body, (item) => {
        switch (item.event) {
            case 'thread':
                currentThreadId = item.thread_id;
                break;

            case 'answer_chunk':
                typed += item.content;
                paint(typed, true);
                break;

            case 'answer':
                candidate = item.content;
                discardDraft();
                if (candidate) paint(candidate, false);
                break;

            case 'tool_calls':
                discardDraft();
                markWorking();
                break;

            // auto_approved and tool_result say which tool ran and what it
            // returned. The user waits either way, so the line stays generic.

            case 'validation':
                if (item.status === 'VALID') {
                    if (candidate) paint(candidate, false);
                } else {
                    discardDraft();
                    markWorking();
                }
                break;

            case 'awaiting_approval':
                discardDraft();
                awaiting = item;
                progressAllowed = false;
                removeLoadingMessage();
                break;

            case 'error':
                discardDraft();
                removeLoadingMessage();
                addMessage(item.message, 'system');
                break;

            case 'rejected':
                // A guardrail refusal is the whole reply. Assigning it to
                // candidate is what stops the end of the stream from painting
                // an empty bubble over it.
                candidate = item.message;
                progressAllowed = false;
                removeLoadingMessage();
                paint(candidate, false);
                break;

            case 'completed':
                if (!shown) paint(candidate || item.answer, false);
                break;
        }
    });

    removeLoadingMessage();
    if (!awaiting && (shown || candidate)) {
        // The stream is over now, so a bubble must not keep a blinking caret.
        paint(candidate || typed, false);
    }

    return awaiting;
}

async function startHITLConversation(message, userId) {
    const awaiting = await runStream(`${API_BASE}/chat/stream`, {
        question: message,
        user_id: userId,
        attached_documents: attachedDocuments.length > 0 ? attachedDocuments : null,
        thread_id: currentThreadId
    });

    if (awaiting) {
        isWaitingForApproval = true;
        showApprovalPanel(awaiting);
    }
}

async function handleApproval(approved) {
    if (!currentThreadId || !isWaitingForApproval) return;
    
    const feedback = feedbackInput.value.trim();
    
    approveBtn.disabled = true;
    rejectBtn.disabled = true;
    approvalStatus.textContent = 'Processing...';
    addLoadingMessage();
    
    try {
        if (approved) {
            addMessage(`[Approved] ${feedback ? feedback : 'Action approved'}`, 'approval');
        } else {
            addMessage(`[Rejected] ${feedback || 'Action rejected'}`, 'rejection');
        }

        const awaiting = await runStream(
            `${API_BASE}/approval/${currentThreadId}/stream`,
            { approved, feedback }
        );

        if (awaiting) {
            showApprovalPanel(awaiting);
        } else {
            hideApprovalPanel();
            isWaitingForApproval = false;
            // Keep currentThreadId: it is what makes the next question a turn in
            // this conversation instead of a brand-new thread with no history.
        }
        
    } catch (error) {
        addMessage(`Error: ${error.message}`, 'system');
        console.error('Approval error:', error);
        hideApprovalPanel();
        isWaitingForApproval = false;
    } finally {
        removeLoadingMessage();
        approveBtn.disabled = false;
        rejectBtn.disabled = false;
    }
}

sendBtn.addEventListener('click', sendMessage);

userInput.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault();
        sendMessage();
    }
});

approveBtn.addEventListener('click', () => handleApproval(true));
rejectBtn.addEventListener('click', () => handleApproval(false));

userIdInput.addEventListener('change', () => {
    if (isWaitingForApproval) {
        addMessage('Note: User ID changed. Current HITL session will continue with the original user.', 'system');
    }
});

// -----------------------------
// Document Attachment
// -----------------------------

const fileInput = document.getElementById('file-input');
const attachBtn = document.getElementById('attach-btn');

attachBtn.addEventListener('click', () => fileInput.click());

fileInput.addEventListener('change', async () => {
    const file = fileInput.files[0];
    if (!file) return;

    // Show file as attachment preview above input (like ChatGPT)
    attachDocument(file.name);

    try {
        const formData = new FormData();
        formData.append('file', file);

        const response = await fetchWithTimeout(`${API_BASE}/documents/upload`, {
            method: 'POST',
            body: formData,
        });

        const data = await response.json();

        if (data.status === 'uploaded') {
            // File uploaded successfully - it's now attached and ready to send with next message
            console.log(`File "${file.name}" uploaded and indexed (${data.chunks_created} chunks)`);
            if (data.message) addMessage(data.message, 'system');
        } else {
            addMessage(`Upload error: ${data.error}`, 'system');
            detachDocument(file.name);
        }
    } catch (error) {
        if (error.name === 'AbortError') {
            addMessage('Upload timed out. Please try again.', 'system');
        } else {
            addMessage(`Upload failed: ${error.message}`, 'system');
        }
        detachDocument(file.name);
    }

    fileInput.value = '';
});

function attachDocument(filename) {
    if (!attachedDocuments.includes(filename)) {
        attachedDocuments.push(filename);
        renderAttachedChips();
    }
}

function detachDocument(filename) {
    attachedDocuments = attachedDocuments.filter(f => f !== filename);
    renderAttachedChips();
}

function renderAttachedChips() {
    if (attachedDocuments.length === 0) {
        attachedFilesSection.classList.add('hidden');
        attachedChips.innerHTML = '';
        return;
    }

    attachedFilesSection.classList.remove('hidden');
    attachedChips.innerHTML = attachedDocuments.map(filename => `
        <span class="attached-chip">
            <span class="chip-icon">📎</span>
            <span class="chip-name">${filename}</span>
            <span class="chip-remove" onclick="detachDocument('${filename}')">×</span>
        </span>
    `).join('');
}

console.log('Chat interface initialized');
console.log(`API Base: ${API_BASE}`);
