"""
Voice Live Gradio UI Application with Function Calling
A web-based UI for real-time voice conversations with Azure Voice Live API
"""
from __future__ import annotations
import os
import sys
import asyncio
import json
import base64
import threading
import queue
from datetime import datetime, timezone
from typing import Union, Optional, Dict, Any, Mapping, Callable, cast, Generator
import logging

# Set up logging
logging.basicConfig(
    format='%(asctime)s:%(name)s:%(levelname)s:%(message)s',
    level=logging.INFO
)
logger = logging.getLogger(__name__)

try:
    import gradio as gr
    from dotenv import load_dotenv
    from azure.core.credentials import AzureKeyCredential
    from azure.identity.aio import DefaultAzureCredential
    from azure.ai.voicelive.aio import connect
    from azure.ai.voicelive.models import (
        AudioEchoCancellation,
        AudioNoiseReduction,
        AzureStandardVoice,
        InputAudioFormat,
        ItemType,
        Modality,
        OutputAudioFormat,
        RequestSession,
        ServerEventType,
        ServerVad,
        FunctionTool,
        FunctionCallOutputItem,
        ToolChoiceLiteral,
        AudioInputTranscriptionOptions,
        Tool,
    )
    import pyaudio
    import numpy as np
    DEPENDENCIES_AVAILABLE = True
except ImportError as e:
    DEPENDENCIES_AVAILABLE = False
    MISSING_DEP = str(e)

# Load environment variables
load_dotenv()


class AudioProcessor:
    """Handles real-time audio capture and playback."""
    
    class AudioPlaybackPacket:
        def __init__(self, seq_num: int, data: Optional[bytes]):
            self.seq_num = seq_num
            self.data = data

    def __init__(self, connection, event_queue: queue.Queue):
        self.connection = connection
        self.event_queue = event_queue
        self.audio = pyaudio.PyAudio()
        self.format = pyaudio.paInt16
        self.channels = 1
        self.rate = 24000
        self.chunk_size = 1200
        self.input_stream = None
        self.playback_queue: queue.Queue = queue.Queue()
        self.playback_base = 0
        self.next_seq_num = 0
        self.output_stream: Optional[pyaudio.Stream] = None
        self.loop = None
        self.is_capturing = False

    def start_capture(self):
        if self.input_stream:
            return
            
        self.loop = asyncio.get_event_loop()
        self.is_capturing = True
        
        def _capture_callback(in_data, _frame_count, _time_info, _status_flags):
            if not self.is_capturing:
                return (None, pyaudio.paComplete)
            audio_base64 = base64.b64encode(in_data).decode("utf-8")
            asyncio.run_coroutine_threadsafe(
                self.connection.input_audio_buffer.append(audio=audio_base64), self.loop
            )
            return (None, pyaudio.paContinue)

        try:
            self.input_stream = self.audio.open(
                format=self.format,
                channels=self.channels,
                rate=self.rate,
                input=True,
                frames_per_buffer=self.chunk_size,
                stream_callback=_capture_callback,
            )
            logger.info("Started audio capture")
        except Exception as e:
            logger.exception("Failed to start audio capture")
            self.event_queue.put(("error", f"Audio capture error: {e}"))

    def start_playback(self):
        if self.output_stream:
            return

        remaining = bytes()
        
        def _playback_callback(_in_data, frame_count, _time_info, _status_flags):
            nonlocal remaining
            frame_count *= pyaudio.get_sample_size(pyaudio.paInt16)
            out = remaining[:frame_count]
            remaining = remaining[frame_count:]

            while len(out) < frame_count:
                try:
                    packet = self.playback_queue.get_nowait()
                except queue.Empty:
                    out = out + bytes(frame_count - len(out))
                    continue

                if not packet or not packet.data:
                    break

                if packet.seq_num < self.playback_base:
                    if len(remaining) > 0:
                        remaining = bytes()
                    continue

                num_to_take = frame_count - len(out)
                out = out + packet.data[:num_to_take]
                remaining = packet.data[num_to_take:]

            if len(out) >= frame_count:
                return (out, pyaudio.paContinue)
            else:
                return (out, pyaudio.paComplete)

        try:
            self.output_stream = self.audio.open(
                format=self.format,
                channels=self.channels,
                rate=self.rate,
                output=True,
                frames_per_buffer=self.chunk_size,
                stream_callback=_playback_callback
            )
        except Exception as e:
            logger.exception("Failed to initialize audio playback")
            self.event_queue.put(("error", f"Audio playback error: {e}"))

    def _get_and_increase_seq_num(self):
        seq = self.next_seq_num
        self.next_seq_num += 1
        return seq

    def queue_audio(self, audio_data: Optional[bytes]) -> None:
        self.playback_queue.put(
            AudioProcessor.AudioPlaybackPacket(
                seq_num=self._get_and_increase_seq_num(),
                data=audio_data))

    def skip_pending_audio(self):
        self.playback_base = self._get_and_increase_seq_num()

    def shutdown(self):
        self.is_capturing = False
        
        if self.input_stream:
            try:
                self.input_stream.stop_stream()
                self.input_stream.close()
            except:
                pass
            self.input_stream = None

        if self.output_stream:
            self.skip_pending_audio()
            self.queue_audio(None)
            try:
                self.output_stream.stop_stream()
                self.output_stream.close()
            except:
                pass
            self.output_stream = None

        if self.audio:
            self.audio.terminate()


class VoiceLiveSession:
    """Manages a Voice Live session with function calling."""

    def __init__(self):
        self.connection = None
        self.audio_processor = None
        self.is_running = False
        self.event_queue: queue.Queue = queue.Queue()
        self._pending_function_call = None
        self._active_response = False
        self._response_api_done = False
        self.conversation_started = False
        
        # Available functions
        self.available_functions: Dict[str, Callable] = {
            "get_current_time": self.get_current_time,
            "get_current_weather": self.get_current_weather,
            "calculate": self.calculate,
            "search_web": self.search_web,
        }

    async def start(self, endpoint: str, api_key: str, model: str, voice: str, instructions: str, use_default_credential: bool = False):
        """Start the voice session."""
        self.is_running = True
        self.event_queue.put(("status", "🔌 Connecting to Voice Live API..."))
        
        try:
            # Use DefaultAzureCredential or API Key
            if use_default_credential:
                credential = DefaultAzureCredential()
                self.event_queue.put(("status", "🔑 Using DefaultAzureCredential..."))
            else:
                credential = AzureKeyCredential(api_key)
            
            async with connect(
                endpoint=endpoint,
                credential=credential,
                model=model,
            ) as connection:
                self.connection = connection
                self.audio_processor = AudioProcessor(connection, self.event_queue)
                
                await self._setup_session(voice, instructions)
                self.audio_processor.start_playback()
                
                self.event_queue.put(("status", "🟢 Connected! Start speaking..."))
                self.event_queue.put(("ready", True))
                
                await self._process_events()
                
        except Exception as e:
            logger.exception("Connection error")
            self.event_queue.put(("error", str(e)))
        finally:
            if self.audio_processor:
                self.audio_processor.shutdown()
            self.is_running = False
            self.event_queue.put(("disconnected", None))

    def stop(self):
        """Stop the session."""
        self.is_running = False
        if self.audio_processor:
            self.audio_processor.shutdown()

    async def _setup_session(self, voice: str, instructions: str):
        """Configure the session."""
        voice_config: Union[AzureStandardVoice, str]
        if "-" in voice and voice.lower() not in ["alloy", "echo", "fable", "onyx", "nova", "shimmer"]:
            voice_config = AzureStandardVoice(name=voice)
        else:
            voice_config = voice

        # Voice Activity Detection settings
        # Increased threshold and silence duration to reduce sensitivity
        # and prevent picking up speaker audio
        turn_detection = ServerVad(
            threshold=0.7,              # Higher = less sensitive (was 0.5)
            prefix_padding_ms=200,      # Less padding before speech
            silence_duration_ms=800     # Wait longer before ending turn (was 500)
        )

        function_tools: list[Tool] = [
            FunctionTool(
                name="get_current_time",
                description="Get the current time in a specified timezone",
                parameters={
                    "type": "object",
                    "properties": {
                        "timezone": {
                            "type": "string",
                            "description": "The timezone (e.g., 'UTC', 'local')",
                        }
                    },
                    "required": [],
                },
            ),
            FunctionTool(
                name="get_current_weather",
                description="Get the current weather for a location",
                parameters={
                    "type": "object",
                    "properties": {
                        "location": {
                            "type": "string",
                            "description": "The city and state/country",
                        },
                        "unit": {
                            "type": "string",
                            "enum": ["celsius", "fahrenheit"],
                        },
                    },
                    "required": ["location"],
                },
            ),
            FunctionTool(
                name="calculate",
                description="Perform mathematical calculations",
                parameters={
                    "type": "object",
                    "properties": {
                        "expression": {
                            "type": "string",
                            "description": "The mathematical expression",
                        }
                    },
                    "required": ["expression"],
                },
            ),
            FunctionTool(
                name="search_web",
                description="Search the web for information",
                parameters={
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "The search query",
                        }
                    },
                    "required": ["query"],
                },
            ),
        ]

        session_config = RequestSession(
            modalities=[Modality.TEXT, Modality.AUDIO],
            instructions=instructions,
            voice=voice_config,
            input_audio_format=InputAudioFormat.PCM16,
            output_audio_format=OutputAudioFormat.PCM16,
            turn_detection=turn_detection,
            input_audio_echo_cancellation=AudioEchoCancellation(),
            input_audio_noise_reduction=AudioNoiseReduction(type="azure_deep_noise_suppression"),
            tools=function_tools,
            tool_choice=ToolChoiceLiteral.AUTO,
            input_audio_transcription=AudioInputTranscriptionOptions(model="whisper-1"),
        )

        await self.connection.session.update(session=session_config)

    async def _process_events(self):
        """Process events from Voice Live."""
        try:
            async for event in self.connection:
                if not self.is_running:
                    break
                await self._handle_event(event)
        except Exception as e:
            logger.exception("Error processing events")
            self.event_queue.put(("error", str(e)))

    async def _handle_event(self, event):
        """Handle Voice Live events."""
        if event.type == ServerEventType.SESSION_UPDATED:
            if not self.conversation_started:
                self.conversation_started = True
                await self.connection.response.create()
            self.audio_processor.start_capture()

        elif event.type == ServerEventType.INPUT_AUDIO_BUFFER_SPEECH_STARTED:
            self.event_queue.put(("user_speaking", True))
            self.audio_processor.skip_pending_audio()
            if self._active_response and not self._response_api_done:
                try:
                    await self.connection.response.cancel()
                except:
                    pass

        elif event.type == ServerEventType.INPUT_AUDIO_BUFFER_SPEECH_STOPPED:
            self.event_queue.put(("user_speaking", False))

        elif event.type == ServerEventType.RESPONSE_CREATED:
            self._active_response = True
            self._response_api_done = False
            self.event_queue.put(("assistant_speaking", True))

        elif event.type == ServerEventType.RESPONSE_AUDIO_DELTA:
            self.audio_processor.queue_audio(event.delta)

        elif event.type == ServerEventType.RESPONSE_AUDIO_DONE:
            self.event_queue.put(("assistant_speaking", False))

        elif event.type == ServerEventType.RESPONSE_DONE:
            self._active_response = False
            self._response_api_done = True
            if self._pending_function_call and "arguments" in self._pending_function_call:
                await self._execute_function_call(self._pending_function_call)
                self._pending_function_call = None

        elif event.type == ServerEventType.CONVERSATION_ITEM_CREATED:
            if event.item.type == ItemType.FUNCTION_CALL:
                self._pending_function_call = {
                    "name": event.item.name,
                    "call_id": event.item.call_id,
                    "previous_item_id": event.item.id
                }
                self.event_queue.put(("function_call", event.item.name))

        elif event.type == ServerEventType.RESPONSE_FUNCTION_CALL_ARGUMENTS_DONE:
            if self._pending_function_call and event.call_id == self._pending_function_call["call_id"]:
                self._pending_function_call["arguments"] = event.arguments

        elif event.type == ServerEventType.CONVERSATION_ITEM_INPUT_AUDIO_TRANSCRIPTION_COMPLETED:
            if hasattr(event, 'transcript'):
                self.event_queue.put(("transcript_user", event.transcript))

        elif event.type == ServerEventType.RESPONSE_AUDIO_TRANSCRIPT_DONE:
            if hasattr(event, 'transcript'):
                self.event_queue.put(("transcript_assistant", event.transcript))

        elif event.type == ServerEventType.ERROR:
            self.event_queue.put(("error", event.error.message))

    async def _execute_function_call(self, function_call_info):
        """Execute a function call."""
        function_name = function_call_info["name"]
        call_id = function_call_info["call_id"]
        previous_item_id = function_call_info["previous_item_id"]
        arguments = function_call_info["arguments"]

        try:
            if function_name in self.available_functions:
                self.event_queue.put(("function_executing", function_name))
                result = self.available_functions[function_name](arguments)
                
                function_output = FunctionCallOutputItem(call_id=call_id, output=json.dumps(result))
                await self.connection.conversation.item.create(
                    previous_item_id=previous_item_id, 
                    item=function_output
                )
                
                self.event_queue.put(("function_result", {"name": function_name, "result": result}))
                await self.connection.response.create()
        except Exception as e:
            self.event_queue.put(("error", f"Function error: {e}"))

    # Built-in functions
    def get_current_time(self, arguments):
        args = json.loads(arguments) if isinstance(arguments, str) else (arguments or {})
        tz = args.get("timezone", "local")
        now = datetime.now() if tz == "local" else datetime.now(timezone.utc)
        return {"time": now.strftime("%I:%M:%S %p"), "date": now.strftime("%A, %B %d, %Y"), "timezone": tz}

    def get_current_weather(self, arguments):
        args = json.loads(arguments) if isinstance(arguments, str) else (arguments or {})
        location = args.get("location", "Unknown")
        unit = args.get("unit", "celsius")
        return {"location": location, "temperature": 22 if unit == "celsius" else 72, "unit": unit, "condition": "Partly Cloudy", "humidity": 65}

    def calculate(self, arguments):
        args = json.loads(arguments) if isinstance(arguments, str) else (arguments or {})
        expression = args.get("expression", "")
        try:
            allowed_chars = set("0123456789+-*/.() ")
            if all(c in allowed_chars for c in expression):
                result = eval(expression)
                return {"expression": expression, "result": result}
            return {"error": "Invalid expression"}
        except Exception as e:
            return {"error": str(e)}

    def search_web(self, arguments):
        args = json.loads(arguments) if isinstance(arguments, str) else (arguments or {})
        query = args.get("query", "")
        return {"query": query, "results": [{"title": f"Result for '{query}'", "snippet": "Sample search result."}]}


# Global session
session: Optional[VoiceLiveSession] = None
session_thread: Optional[threading.Thread] = None


def run_session(endpoint: str, api_key: str, model: str, voice: str, instructions: str, use_default_credential: bool):
    """Run the session in a background thread."""
    global session
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:
        loop.run_until_complete(session.start(endpoint, api_key, model, voice, instructions, use_default_credential))
    finally:
        loop.close()


def connect_session(endpoint: str, api_key: str, model: str, voice: str, instructions: str, use_default_credential: bool):
    """Connect to Voice Live."""
    global session, session_thread
    
    if not endpoint:
        return "❌ Please enter Endpoint", "", "", gr.update(interactive=True), gr.update(interactive=False)
    
    if not use_default_credential and not api_key:
        return "❌ Please enter API Key or enable DefaultAzureCredential", "", "", gr.update(interactive=True), gr.update(interactive=False)
    
    session = VoiceLiveSession()
    session_thread = threading.Thread(target=run_session, args=(endpoint, api_key, model, voice, instructions, use_default_credential), daemon=True)
    session_thread.start()
    
    auth_method = "DefaultAzureCredential" if use_default_credential else "API Key"
    return f"🟡 Connecting with {auth_method}...", "", "", gr.update(interactive=False), gr.update(interactive=True)


def disconnect_session():
    """Disconnect from Voice Live."""
    global session
    if session:
        session.stop()
        session = None
    return "⚪ Disconnected", gr.update(interactive=True), gr.update(interactive=False)


def poll_events(conversation: str, functions: str, status: str):
    """Poll for events from the session."""
    global session
    
    if not session:
        return conversation, functions, status
    
    # Process all available events
    while True:
        try:
            event_type, data = session.event_queue.get_nowait()
            timestamp = datetime.now().strftime("%H:%M:%S")
            
            if event_type == "status":
                status = data
            elif event_type == "ready":
                status = "🟢 Ready - Start speaking!"
            elif event_type == "user_speaking":
                status = "🎤 Listening..." if data else "🟢 Ready"
            elif event_type == "assistant_speaking":
                status = "🤖 Speaking..." if data else "🟢 Ready"
            elif event_type == "transcript_user":
                conversation += f"\n[{timestamp}] 👤 You: {data}"
            elif event_type == "transcript_assistant":
                conversation += f"\n[{timestamp}] 🤖 Assistant: {data}"
            elif event_type == "function_call":
                functions += f"\n[{timestamp}] 🔧 Calling: {data}"
            elif event_type == "function_executing":
                functions += f"\n[{timestamp}] ⏳ Executing: {data}"
            elif event_type == "function_result":
                functions += f"\n[{timestamp}] ✅ {data['name']}: {json.dumps(data['result'])}"
            elif event_type == "error":
                status = f"🔴 Error: {data}"
                conversation += f"\n[{timestamp}] ❌ Error: {data}"
            elif event_type == "disconnected":
                status = "⚪ Disconnected"
                
        except queue.Empty:
            break
    
    return conversation, functions, status


def check_audio_devices():
    """Check for available audio devices."""
    try:
        p = pyaudio.PyAudio()
        input_count = sum(1 for i in range(p.get_device_count()) 
                         if p.get_device_info_by_index(i).get("maxInputChannels", 0) > 0)
        output_count = sum(1 for i in range(p.get_device_count())
                          if p.get_device_info_by_index(i).get("maxOutputChannels", 0) > 0)
        p.terminate()
        
        if input_count == 0:
            return "❌ No microphone detected!"
        if output_count == 0:
            return "❌ No speakers detected!"
        return f"✅ Audio ready: {input_count} input(s), {output_count} output(s)"
    except Exception as e:
        return f"❌ Audio error: {e}"


def create_ui():
    """Create the Gradio interface."""
    
    with gr.Blocks(title="🎙️ Voice Live Assistant", theme=gr.themes.Soft()) as demo:
        gr.Markdown("""
        # 🎙️ Azure Voice Live - Function Calling Assistant
        
        Talk naturally with an AI assistant that can call functions to get real-time information.
        """)
        
        with gr.Row():
            with gr.Column(scale=2):
                # Configuration
                with gr.Accordion("⚙️ Configuration", open=True):
                    endpoint = gr.Textbox(
                        label="Endpoint",
                        placeholder="https://your-resource.services.ai.azure.com/",
                        value=os.environ.get("AZURE_VOICELIVE_ENDPOINT", ""),
                        type="text"
                    )
                    api_key = gr.Textbox(
                        label="API Key",
                        placeholder="Your Azure Voice Live API key",
                        value=os.environ.get("AZURE_VOICELIVE_API_KEY", ""),
                        type="password"
                    )
                    
                    with gr.Row():
                        model = gr.Dropdown(
                            label="Model",
                            choices=[
                                # GPT Realtime models
                                "gpt-realtime",
                                "gpt-realtime-mini",
                                # GPT-4o models
                                "gpt-4o",
                                "gpt-4o-mini",
                                # GPT-4.1 models
                                "gpt-4.1",
                                "gpt-4.1-mini",
                                # GPT-5 models
                                "gpt-5",
                                "gpt-5-mini",
                                "gpt-5-nano",
                                "gpt-5-chat",
                                # Phi models
                                "phi4-mm-realtime",
                                "phi4-mini",
                            ],
                            value=os.environ.get("AZURE_VOICELIVE_MODEL", "gpt-4o-mini")
                        )
                        voice = gr.Dropdown(
                            label="Voice",
                            choices=[
                                "en-US-Ava:DragonHDLatestNeural",
                                "en-US-AvaNeural",
                                "en-US-GuyNeural",
                                "en-US-JennyNeural",
                                "alloy", "echo", "fable", "onyx", "nova", "shimmer"
                            ],
                            value=os.environ.get("AZURE_VOICELIVE_VOICE", "en-US-Ava:DragonHDLatestNeural")
                        )
                    
                    instructions = gr.Textbox(
                        label="System Instructions",
                        placeholder="Instructions for the AI assistant...",
                        value="You are a helpful AI assistant with access to functions. Use the functions when appropriate to provide accurate information.",
                        lines=2
                    )
                    
                    use_default_credential = gr.Checkbox(
                        label="🔑 Use DefaultAzureCredential (no API key needed)",
                        value=True,
                        info="Uses Azure CLI, Managed Identity, or other Azure auth methods"
                    )
                
                # Controls
                with gr.Row():
                    connect_btn = gr.Button("🔌 Connect", variant="primary", size="lg")
                    disconnect_btn = gr.Button("🔌 Disconnect", variant="stop", size="lg", interactive=False)
                
                # Status
                with gr.Row():
                    status_text = gr.Textbox(label="Status", value="⚪ Disconnected", interactive=False)
                    audio_status = gr.Textbox(label="Audio", value=check_audio_devices(), interactive=False)
            
            with gr.Column(scale=3):
                # Conversation
                conversation = gr.Textbox(
                    label="💬 Conversation",
                    placeholder="Conversation will appear here...",
                    lines=15,
                    max_lines=20,
                    interactive=False
                )
                
                # Function calls
                functions = gr.Textbox(
                    label="🔧 Function Calls",
                    placeholder="Function calls will appear here...",
                    lines=6,
                    max_lines=10,
                    interactive=False
                )
                
                clear_btn = gr.Button("🗑️ Clear", size="sm")
        
        # Available functions info
        gr.Markdown("""
        ### 📋 Available Functions
        
        | Function | Description | Try saying... |
        |----------|-------------|---------------|
        | `get_current_time` | Get current time | "What time is it?" |
        | `get_current_weather` | Get weather info | "What's the weather in Seattle?" |
        | `calculate` | Math calculations | "Calculate 25 times 17" |
        | `search_web` | Web search | "Search for Python tutorials" |
        """)
        
        # Timer for polling events
        timer = gr.Timer(0.1, active=True)
        
        # Event handlers
        connect_btn.click(
            fn=connect_session,
            inputs=[endpoint, api_key, model, voice, instructions, use_default_credential],
            outputs=[status_text, conversation, functions, connect_btn, disconnect_btn]
        )
        
        disconnect_btn.click(
            fn=disconnect_session,
            inputs=[],
            outputs=[status_text, connect_btn, disconnect_btn]
        )
        
        clear_btn.click(
            fn=lambda: ("", ""),
            inputs=[],
            outputs=[conversation, functions]
        )
        
        timer.tick(
            fn=poll_events,
            inputs=[conversation, functions, status_text],
            outputs=[conversation, functions, status_text]
        )
    
    return demo


def main():
    """Main entry point."""
    print("🎙️ Azure Voice Live - Gradio UI")
    print("=" * 40)
    
    if not DEPENDENCIES_AVAILABLE:
        print(f"❌ Missing dependencies: {MISSING_DEP}")
        print("\nInstall with:")
        print("  pip install gradio azure-ai-voicelive pyaudio azure-identity python-dotenv")
        sys.exit(1)
    
    demo = create_ui()
    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=False,
        inbrowser=True
    )


if __name__ == "__main__":
    main()
