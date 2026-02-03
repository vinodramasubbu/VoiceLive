# 🎙️ Azure Voice Live - Voice Assistant

A real-time voice conversation app with AI function calling using Azure Voice Live API.

## Quick Start

### 1. Get Your Azure Credentials

Go to **[Azure Portal](https://portal.azure.com)** → Your **Azure AI Services** resource → **Keys and Endpoint**

| What you need | Where to find it |
|---------------|------------------|
| **Endpoint** | Copy the Endpoint URL (e.g., `https://your-resource.services.ai.azure.com/`) |
| **API Key** (optional) | Copy Key 1 or Key 2 |

> **Tip**: If using `DefaultAzureCredential`, you don't need an API key - just run `az login` first!

### 2. Configure `.env`

```bash
copy .env.example .env
```

Edit `.env`:
```env
AZURE_VOICELIVE_ENDPOINT=https://YOUR-RESOURCE.services.ai.azure.com/
AZURE_VOICELIVE_MODEL=gpt-4o-mini
AZURE_VOICELIVE_VOICE=en-US-Ava:DragonHDLatestNeural
```

### 3. Install & Run

```powershell
# Create virtual environment
python -m venv .venv
.venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt

# Login to Azure (if using DefaultAzureCredential)
az login

# Run the app
python voice_live_gradio.py
```

The app opens in your browser at **http://127.0.0.1:7860**

---

## How to Use

1. **Click "Connect"** - Wait for status to show 🟢 Ready
2. **Talk!** - Speak into your microphone
3. **Listen** - The AI responds through your speakers
4. **Try functions** - Say things like:
   - *"What time is it?"*
   - *"What's the weather in London?"*
   - *"Calculate 15 times 23"*

### ⚠️ Important: Use Headphones!
To avoid echo (assistant hearing itself), use headphones or a headset.

---

## Supported Models

| Tier | Models | Cost |
|------|--------|------|
| **Basic** | `gpt-4o-mini`, `gpt-4.1-mini`, `gpt-realtime-mini` | Lower |
| **Pro** | `gpt-4o`, `gpt-4.1`, `gpt-5`, `gpt-realtime` | Higher |
| **Lite** | `phi4-mini`, `phi4-mm-realtime`, `gpt-5-nano` | Lowest |

---

## Troubleshooting

| Problem | Solution |
|---------|----------|
| Can't hear assistant | Check speakers are default output device |
| Assistant can't hear me | Check mic is default input device, increase volume |
| Echo/feedback loop | **Use headphones!** |
| Connection error | Verify endpoint URL ends with `/`, check `az login` |

---

## Files

| File | Description |
|------|-------------|
| `voice_live_gradio.py` | Main app (Gradio web UI) |
| `.env` | Your configuration |
| `requirements.txt` | Python dependencies |
