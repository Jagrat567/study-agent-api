# importing modules
from google import genai
from google.genai import types
from dotenv import load_dotenv
import numpy as np
import chromadb
from pypdf import PdfReader
load_dotenv()

client = genai.Client()

# TOOLS
def calculate(expression):
    if "**" in expression:
        return "not allowed"
    for character in expression:
        if character not in "0123456789+-*()/. ":
            return "not allowed"
        
    return eval(expression)

def save_note(text):
    with open("notes.txt","a") as f:
        f.write(text)
        f.write("\n")

    return "saved"


# TOOLS DESCRIPTION
calculate_dec1 = {
    "name":"calculate",
    "description":"Math expression, e.g. 23*47",
    "parameters":{
        "type":"object",
        "properties":{
            "expression":{"type":"string","description":"expression which needs to be evaluated"}
        },
        "required":["expression"],
    },
}

save_note_dec1 = {
    "name":"save_note",
    "description": "Save a note. Use only when the user asks to save or note something.",
    "parameters":{
        "type":"object",
        "properties":{
            "text":{"type":"string","description":"text which needs to be stored"}
        },
        "required":["text"],
    },
}

search_notes_dec1 = {
    "name":"search_notes",
    "description": "Search the PDF about RAG. Use it for any question about RAG, chunking, embeddings or retrieval.",
    "parameters":{
        "type":"object",
        "properties":{
            "query":{"type":"string","description":"text which needs to be searched"}
        },
        "required":["query"],
    },
}

config = types.GenerateContentConfig(
    tools=[types.Tool(function_declarations=[calculate_dec1, save_note_dec1, search_notes_dec1])],
    system_instruction="You are a helpful assistant. Use calculate for math, and save_note only when the user asks to save something.Use save_note only if the user says save or note. Otherwise just reply, and do not save.Use search_notes for questions about RAG.",
    max_output_tokens=1000
)


def embed(text):
    resp = client.models.embed_content(model="gemini-embedding-001", contents=text)
    return np.array(resp.embeddings[0].values)

def make_chunks(text, size=50, overlap=10):
    words = text.split()
    chunks = []
    for i in range(0, len(words), size - overlap):
        chunks.append(" ".join(words[i:i+size]))
    return chunks


reader = PdfReader("doc.pdf")
text = " ".join(page.extract_text() for page in reader.pages)
notes = make_chunks(text)


db = chromadb.PersistentClient(path="db")
collection = db.get_or_create_collection("doc")

if collection.count() == 0:
    collection.add(
        ids=[str(i) for i in range(len(notes))],
        documents=notes,
        embeddings=[embed(n).tolist() for n in notes]
    )


def search_notes(query):
    query_emb = embed(query)
    results = collection.query(query_embeddings=[query_emb.tolist()], n_results=8)
    context = "\n".join(results["documents"][0])

    return context

# print(search_notes("two stages of RAG"))

tools = {"search_notes": search_notes, "calculate":calculate, "save_note":save_note}


def run_agent(goal):
    total_tokens = 0
    contents = []
    contents.append({"role":"user","parts":[{"text":goal}]})
    resp = client.models.generate_content(
                model="gemini-3.5-flash-lite",
                contents=contents,
                config=config
            )
    total_tokens += resp.usage_metadata.total_token_count or 0

    for _ in range(5):
        model_content = resp.candidates[0].content
        # part = model_content.parts[0]
        parts = model_content.parts

        responses = []

        for part in parts:
            if part.function_call:
            
                name = part.function_call.name
                args = part.function_call.args
                print("model wants: ",name, args)
            
                try:
                    result = tools[name](**args)
                except Exception as e:
                    result = f"error: {e}"

                responses.append(
                    types.Part.from_function_response(name=name, response={"result": result})
                )

    

        if not responses:
            contents.append(model_content)
            print(f"TOKENS: {total_tokens}", flush=True)
            return resp.text
        
        contents.append(model_content)
        contents.append(
            types.Content(
                role="user",
                parts=responses
            )
        )

        resp = client.models.generate_content(
                    model="gemini-3.5-flash-lite",
                    contents=contents,
                    config=config 
                )

        total_tokens += resp.usage_metadata.total_token_count or 0

    else:
        return "Stopped: too many steps."


# run_agent("Find the two stages of RAG and save them to my notes.")