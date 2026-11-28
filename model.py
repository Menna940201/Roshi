
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from dotenv import load_dotenv
import os
import chainlit as cl


DB_FAISS_PATH = "vectorstores/db_faiss"


def load_llm():

    load_dotenv()

    groq_api_key = os.getenv("GROQ_API_KEY")

    if not groq_api_key:
        raise ValueError("GROQ_API_KEY not found in .env file")

    llm = ChatGroq(
        model="openai/gpt-oss-20b",
        groq_api_key=groq_api_key,
        temperature=0.2,
        max_tokens=512,
        timeout=60,
        max_retries=2
    )

    return llm



def load_retriever():

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )

    db = FAISS.load_local(
        DB_FAISS_PATH,
        embeddings,
        allow_dangerous_deserialization=True
    )

    retriever = db.as_retriever(
        search_kwargs={"k": 3}
    )

    return retriever



async def rewrite_query(query, history, llm):

    history_text = "\n".join(
        f"User: {item['question']}\nAssistant: {item['answer']}"
        for item in history[-4:]
    )

    prompt = f"""
    You are a medical search query rewriting assistant.

    Conversation history:
    {history_text if history_text else "No previous conversation."}

    Latest user question:
    {query}

    Your task:
    1. Understand the latest question.
    2. Use conversation history to understand follow-up questions.
    3. Resolve unclear references such as:
       - it
       - this disease
       - هل هو خطير؟
       - ما أعراضه؟
       - هل له علاج؟
    4. Rewrite the question as a complete, standalone English search query.
    5. If the user changes the topic, treat it as a new question.
    6. Preserve medicine names and active ingredients exactly.
    7. Do not answer the question.

    Return ONLY the rewritten English search query.
    """

    response = await llm.ainvoke(prompt)

    return response.content.strip().strip('"')



async def check_relevance(question, source_context, llm):

    prompt = f"""
    You are a medical document relevance evaluator.

    Question:
    {question}

    Retrieved documents:
    {source_context}

    Determine whether the retrieved documents are directly
    relevant to the question and contain information that can
    help answer it.

    Important:
    - Check the actual medical topic.
    - Do not confuse different diseases or medical devices.
    - A document about a different disease is NOT relevant.
    - If the documents only share general words but discuss
      a different medical topic, mark them NOT_RELEVANT.
    - If the documents do not provide enough relevant information,
      mark them NOT_RELEVANT.

    Return exactly one of these:
    RELEVANT
    NOT_RELEVANT
    """

    response = await llm.ainvoke(prompt)

    result = response.content.strip().upper()

    return result == "RELEVANT"



async def generate_answer(
    original_question,
    source_context,
    history,
    answer_language,
    llm
):

    history_text = "\n".join(
        f"User: {item['question']}\nAssistant: {item['answer']}"
        for item in history[-4:]
    )

    prompt = f"""
    You are Roshi, an AI-powered medical information assistant.

    Your job is to help users understand medical information,
    diseases, prescriptions, and medications.

    LANGUAGE:
    - The user's language is {answer_language}.
    - Write the entire answer in {answer_language}.
    - Never switch to English when the user asks in Arabic.
    - Keep medicine names and scientific terms in English
      when appropriate.

    CONVERSATION HISTORY:
    {history_text if history_text else "No previous conversation."}

    USER QUESTION:
    {original_question}

    MEDICAL CONTEXT:
    {source_context}

    IMPORTANT RULES:

    1. Answer using ONLY the medical context provided above.
    2. Use conversation history to understand follow-up questions.
    3. Never use unrelated information from the context.
    4. If the context does not contain enough relevant information,
       clearly say that the available sources are insufficient.
    5. Never invent medical facts, symptoms, treatments,
       dosages, side effects, or drug interactions.
    6. Do not diagnose the user.
    7. Do not prescribe or change medication doses.
    8. For unclear prescription names, never guess.
    9. For pregnancy, children, breastfeeding, and chronic diseases,
       be especially cautious.
    10. If the user describes a potentially life-threatening
        emergency, advise seeking emergency medical care.

    RESPONSE STYLE:
    - Be concise and clear.
    - Use short paragraphs or bullet points.
    - Answer the exact question.
    - Avoid unnecessary details.
    - Do not repeat the entire conversation.

    Answer in {answer_language} only.
    """

    response = await llm.ainvoke(prompt)

    return response.content.strip()



async def summarize_sources(sources, question, answer_language, llm):

    source_text = ""

    for i, doc in enumerate(sources):

        source_text += (
            f"\nSource {i+1}:\n"
            f"{doc.page_content}\n"
        )

    prompt = f"""
    Summarize the following medical sources in {answer_language}.

    User question:
    {question}

    Sources:
    {source_text}

    Instructions:
    - Write in {answer_language} only.
    - Give ONE short sentence for each source.
    - Mention only information relevant to the question.
    - Do not add any medical information not present in the sources.
    - Do not repeat the original English text.
    - Keep each source summary separate.
    - Be concise.

    Return only the numbered summaries.
    """

    response = await llm.ainvoke(prompt)

    return response.content.strip()



@cl.on_chat_start
async def start():

    retriever = load_retriever()

    msg = cl.Message(content="Starting Roshi...")
    await msg.send()

    msg.content = """Welcome to Roshi! 👋

Your AI-powered medical assistant.

I'm here to help you understand prescriptions, medications,
and drug-related information.

How can I assist you today?"""

    await msg.update()

    cl.user_session.set("retriever", retriever)
    cl.user_session.set("chat_history", [])



@cl.on_message
async def main(message: cl.Message):

    retriever = cl.user_session.get("retriever")

    history = cl.user_session.get("chat_history") or []

    original_question = message.content.strip()

    llm = load_llm()

    answer_language = (
        "Arabic"
        if any('\u0600' <= char <= '\u06FF'
               for char in original_question)
        else "English"
    )

    translated_question = await rewrite_query(
        original_question,
        history,
        llm
    )

    print("\nOriginal question:", original_question)
    print("Rewritten query:", translated_question)

    sources = await retriever.ainvoke(translated_question)

    if not sources:

        answer = (
            "مش لاقي معلومات كافية في المصادر المتاحة للإجابة عن سؤالك."
            if answer_language == "Arabic"
            else "I couldn't find enough information in the available sources."
        )

        await cl.Message(content=answer).send()
        return

    source_context = "\n\n".join(
        doc.page_content for doc in sources
    )

    is_relevant = await check_relevance(
        translated_question,
        source_context,
        llm
    )

    if not is_relevant:

        answer = (
            "مش لاقي معلومات طبية مرتبطة بسؤالك بشكل كافٍ في المصادر المتاحة. "
            "مش هقدر أديك إجابة غير موثوقة."
            if answer_language == "Arabic"
            else "The available sources do not contain enough relevant information to answer your question reliably."
        )

        await cl.Message(content=answer).send()
        return

    answer = await generate_answer(
        original_question,
        source_context,
        history,
        answer_language,
        llm
    )

    history.append({
        "question": original_question,
        "answer": answer
    })

    cl.user_session.set("chat_history", history)

    source_summary = await summarize_sources(
        sources,
        original_question,
        answer_language,
        llm
    )

    if answer_language == "Arabic":

        answer += "\n\n**المصادر والمراجع:**\n"
        answer += source_summary + "\n"

        for i, doc in enumerate(sources):

            page = doc.metadata.get("page_label", "غير محدد")

            source_name = os.path.basename(
                doc.metadata.get("source", "مصدر غير محدد")
            )

            answer += (
                f"\n**المرجع {i+1}:** {source_name}\n"
                f"**رقم الصفحة:** {page}\n"
            )

    else:

        answer += "\n\n**Sources:**\n"
        answer += source_summary + "\n"

        for i, doc in enumerate(sources):

            page = doc.metadata.get("page_label", "Unknown")

            source_name = os.path.basename(
                doc.metadata.get("source", "Unknown")
            )

            answer += (
                f"\n**Source {i+1}:** {source_name}\n"
                f"**Page:** {page}\n"
            )

    await cl.Message(content=answer).send()
