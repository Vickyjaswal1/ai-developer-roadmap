# 🧠 Prompt Engineering — README

## 📦 Setup
```bash
pip install groq
```
Get free API key 👉 https://console.groq.com

---

## 🏗️ Basic Structure

Every API call has 3 roles:

| Role | What it does |
|------|-------------|
| `system` | Controls how AI behaves |
| `user` | Your message/question |
| `assistant` | AI's previous response (for context) |

---

## ✅ 1. System Prompt
> Control how the AI behaves

```python
{"role": "system", "content": "You are an expert Python developer. Answer in short simple points."}
```

---

## ✅ 2. Role Prompting
> Tell AI to act as a specific expert

```python
{"role": "system", "content": "You are a senior Java developer with 10 years experience."}
```

---

## ✅ 3. Structured Output
> Make AI return JSON instead of plain text

```python
{"role": "system", "content": "Always respond in JSON format only."}
```

---

## ✅ 4. Context Handling
> Pass previous messages so AI remembers the conversation

```python
messages=[
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "My name is Vikrant and I am a Python developer."},
    {"role": "assistant", "content": "Nice to meet you Vikrant!"},
    {"role": "user", "content": "What is my name and what do I do?"}
]
```


from groq import Groq
# 👆 Import Groq library into this file

client = Groq(api_key="your-key")
# 👆 Create a client — this is your connection to Groq API
# Like creating a database connection in Spring Boot

response = client.chat.completions.create(...)
# 👆 This is the actual API call — sends your message to the AI
# .chat = we are doing a chat type request
# .completions = asking AI to complete/respond to our message
# .create() = actually sends the request

print(response.choices[0].message.content)
# 👆 response contains the full API response object
# .choices[0] = AI can give multiple responses, we take the first one
# .message = the message object inside that choice
# .content = the actual text of the response



---

## 🔥 Full Working Code

```python
from groq import Groq

client = Groq(api_key="your-api-key-here")

response = client.chat.completions.create(
    model="llama-3.3-70b-versatile",
    messages=[
        {"role": "system", "content": "You are an expert Python developer. Always respond in JSON format."},
        {"role": "user", "content": "Give me 3 facts about FastAPI"}
    ]
)

print(response.choices[0].message.content)
```

---

## 💡 Key Takeaway

```
Better Prompt = Better Output
```

- Be specific in system prompt
- Give AI a role
- Pass full history for context
- Ask for JSON when you need structured data

---

*Part of AI for Developers Roadmap — Phase 3: LLM Engineering*
