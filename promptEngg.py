#Here we gonna start LLM and Prompt Engineering

from dotenv import load_dotenv
import os


from groq import Groq

client = Groq(api_key=os.getenv("GROQ_API_KEY"))

response = client.chat.completions.create(
    model="llama-3.3-70b-versatile",
    messages=[

       # {"role": "system", "content": "You are an expert Python developer. Answer in simple short summary."},
        # ☝️ This is the SYSTEM PROMPT — controls AI behaviour

        #Now let's try Structured Output — make AI return JSON instead of plain text!
        {"role": "system", "content": "You are an expert Python developer. Answer in JSON format."},

        {"role": "user", "content": "What is FastAPI?"}
            # ☝️ This is the USER MESSAGE — your actual question

                ]
)

print(response.choices[0].message.content)