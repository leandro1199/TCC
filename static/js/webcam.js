const video = document.getElementById('video');
const startBtn = document.getElementById('startBtn');
const stopBtn = document.getElementById('stopBtn');
const canvas = document.getElementById('canvas');
const photo = document.getElementById('photo');
const resultado = document.getElementById('resultado');

let stream = null;
let captureInterval = null;
let analisando = false;

async function capturarEAnalisar() {
    if (!stream || analisando) return;
    if (!video.videoWidth || !video.videoHeight) return;

    analisando = true;

    try {
        const context = canvas.getContext('2d');

        canvas.width = video.videoWidth;
        canvas.height = video.videoHeight;

        context.drawImage(video, 0, 0, canvas.width, canvas.height);

        const data = canvas.toDataURL('image/jpeg', 0.8);
        photo.src = data;

        const response = await fetch('/analisar_emocao', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({ imagem: data })
        });

        const dados = await response.json();

        if (dados.erro) {
            resultado.textContent = "Erro: " + dados.erro;
        } else {
            resultado.textContent = `Emoção: ${dados.emocao} | Confiança: ${dados.confianca}%`;
        }
    } catch (error) {
        console.error(error);
        resultado.textContent = "Erro ao processar imagem.";
    } finally {
        analisando = false;
    }
}

startBtn.addEventListener('click', async () => {
    try {
        stream = await navigator.mediaDevices.getUserMedia({
            video: true,
            audio: false
        });

        video.srcObject = stream;

        video.onloadedmetadata = () => {
            if (!captureInterval) {
                captureInterval = setInterval(capturarEAnalisar, 2000);
            }
        };

        resultado.textContent = "Webcam ligada. Análise iniciada.";
    } catch (error) {
        alert("Erro ao acessar webcam: " + error);
    }
});

stopBtn.addEventListener('click', () => {
    if (captureInterval) {
        clearInterval(captureInterval);
        captureInterval = null;
    }

    if (stream) {
        stream.getTracks().forEach(track => track.stop());
        video.srcObject = null;
        stream = null;
    }

    resultado.textContent = "Webcam desligada.";
});