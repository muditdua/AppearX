// Get video element
const video = document.getElementById("video");
const messageDiv = document.getElementById("message");

// Request access to webcam
navigator.mediaDevices.getUserMedia({ video: true })
    .then(stream => {
        video.srcObject = stream;
    })
    .catch(err => {
        console.error("Camera error:", err);
        showMessage("⚠️ Camera access denied");
    });


// Capture current frame from video
function captureFrame() {
    const canvas = document.createElement("canvas");
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    const ctx = canvas.getContext("2d");
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
    return canvas.toDataURL("image/jpeg");
}


// Register face
async function registerFace() {
    const name = document.getElementById("studentName").value.trim();
    if (!name) {
        showMessage("⚠️ Please enter a name before registering");
        return;
    }

    const image = captureFrame();

    try {
        const res = await fetch("/register", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ name, image })
        });

        const data = await res.json();
        showMessage(data.message);
    } catch (err) {
        console.error(err);
        showMessage("❌ Error registering face");
    }
}


// Mark attendance
async function markAttendance() {
    const image = captureFrame();

    try {
        const res = await fetch("/attendance", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ image })
        });

        const data = await res.json();
        showMessage(data.message);
    } catch (err) {
        console.error(err);
        showMessage("❌ Error marking attendance");
    }
}


// Show status messages
function showMessage(msg) {
    messageDiv.innerText = msg;
}
