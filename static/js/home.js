const chatToggle = document.getElementById("chat-toggle");
const chatWidget = document.getElementById("chat-widget");
const chatClose = document.getElementById("chat-close");
const enviarBtn = document.getElementById("enviar-btn");
const mensagemInput = document.getElementById("mensagem");
const chatBox = document.getElementById("chat-box");

function toggleChat() {
    chatWidget.classList.toggle("hidden");

    if (!chatWidget.classList.contains("hidden")) {
        mensagemInput.focus();
    }
}

function addMessage(texto, tipo) {
    const msg = document.createElement("div");
    msg.classList.add("message", tipo);
    msg.textContent = texto;
    chatBox.appendChild(msg);
    chatBox.scrollTop = chatBox.scrollHeight;
}

async function enviarMensagem() {
    const mensagem = mensagemInput.value.trim();

    if (!mensagem) {
        return;
    }

    addMessage(mensagem, "user");
    mensagemInput.value = "";
    enviarBtn.disabled = true;
    enviarBtn.textContent = "Enviando...";

    try {
        const resposta = await fetch("/chat", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({ mensagem: mensagem })
        });

        const data = await resposta.json();

        if (!resposta.ok) {
            addMessage(data.resposta || "Erro ao enviar mensagem.", "bot");
            return;
        }

        addMessage(data.resposta || "Sem resposta do servidor.", "bot");
    } catch (erro) {
        addMessage("Não foi possível conectar ao servidor.", "bot");
        console.error("Erro no chat:", erro);
    } finally {
        enviarBtn.disabled = false;
        enviarBtn.textContent = "Enviar";
        mensagemInput.focus();
    }
}

chatToggle.addEventListener("click", toggleChat);
chatClose.addEventListener("click", toggleChat);
enviarBtn.addEventListener("click", enviarMensagem);

mensagemInput.addEventListener("keydown", function (event) {
    if (event.key === "Enter") {
        event.preventDefault();
        enviarMensagem();
    }
});