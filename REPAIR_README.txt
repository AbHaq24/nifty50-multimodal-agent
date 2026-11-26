Nifty 50 Agent Chat - repair bundle

Overlay these files into your existing project folder, replacing the existing copies:
  llm.py
  agents/coordinator.py
  agents/sql_agent.py

Then open the existing .env file and set:
  GROQ_TEXT_MODEL=openai/gpt-oss-120b
  GROQ_VISION_MODEL=qwen/qwen3.8-27b

Do not replace your GROQ_API_KEY value.

Restart Streamlit after replacing the files:
  Press Ctrl+C in the terminal running Streamlit, then run:
  .\agent\Scripts\python.exe -m streamlit run app.py
