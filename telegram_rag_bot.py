# telegram_rag_bot.py

import os
import logging
import tempfile
from telegram import Update
from telegram.ext import Application, CommandHandler, MessageHandler, filters, ContextTypes

# --- IMPORT YOUR CORE LOGIC ---
from rag_core import get_pdf_text, get_text_chunks, get_vector_store, get_conversation_chain, process_user_query

# Setup basic logging
logging.basicConfig(format='%(asctime)s - %(name)s - %(levelname)s - %(message)s', level=logging.INFO)
logger = logging.getLogger(__name__)

# Global storage for vector store and QA chain (key is chat_id)
# We store the chain to avoid re-initializing the LLM for every message.
USER_DATA = {} 

# --- HANDLERS ---

async def start_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Sends a welcome message and instructions."""
    await update.message.reply_text("Hello! I am your PDF RAG Chatbot. Please send me a **PDF file** to begin, and I will process it for Q&A.")

async def handle_document(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handles PDF file uploads, processes them, and stores the vector store."""
    chat_id = update.message.chat_id
    document = update.message.document
    
    if document.mime_type != 'application/pdf':
        await update.message.reply_text("I only process PDF files. Please send a PDF.")
        return

    await update.message.reply_text(f"Received PDF: {document.file_name}. Processing...")
    
    try:
        # 1. Securely download the file to a temporary location
        # This is crucial for PyPDF2/your RAG functions to read the file content.
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
            pdf_file = await document.get_file()
            await pdf_file.download_to_drive(tmp_file.name)
            pdf_path = tmp_file.name

            # 2. Extract text and create vector store using RAG CORE functions
            raw_text = get_pdf_text(pdf_path)
            text_chunks = get_text_chunks(raw_text)
            vector_store = get_vector_store(text_chunks)
            
        # Clean up the temporary file immediately after processing
        os.remove(pdf_path) 
        
        # 3. Initialize/Update the user's data storage
        api_key = os.environ.get("GEMINI_API_KEY") # Load API key securely
        conversation_chain = get_conversation_chain(api_key)
        
        USER_DATA[chat_id] = {
            'vector_store': vector_store, 
            'conversation_chain': conversation_chain
        }
        
        await update.message.reply_text(f"✅ Successfully processed **{document.file_name}**! You can now ask questions about its content.")

    except Exception as e:
        logger.error(f"Error processing document: {e}")
        await update.message.reply_text("❌ Sorry, an error occurred during document processing. Please check your API key and try again.")
        if 'pdf_path' in locals() and os.path.exists(pdf_path):
             os.remove(pdf_path)


async def handle_question(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handles text messages (user questions) and generates RAG answers."""
    chat_id = update.message.chat_id
    user_question = update.message.text
    
    # Check if a document has been processed for this user
    if chat_id not in USER_DATA or 'vector_store' not in USER_DATA[chat_id]:
        await update.message.reply_text("Please upload a PDF file first so I can establish a knowledge base for you.")
        return

    await update.message.reply_text("Searching for an answer...")

    try:
        # Retrieve stored RAG components
        vector_store = USER_DATA[chat_id]['vector_store']
        conversation_chain = USER_DATA[chat_id]['conversation_chain']
        
        # Process the query using RAG CORE function
        answer = process_user_query(user_question, vector_store, conversation_chain)
        
        # Send the response back
        await update.message.reply_text(answer)

    except Exception as e:
        logger.error(f"Error answering question: {e}")
        await update.message.reply_text("❌ Sorry, I could not generate an answer right now.")


def main() -> None:
    """Start the bot using polling."""
    token = os.environ.get("TELEGRAM_BOT_TOKEN") 
    
    if not token:
        logger.error("TELEGRAM_BOT_TOKEN environment variable not found. Bot cannot start.")
        return

    # Create the Application
    application = Application.builder().token(token).build()

    # Register handlers
    application.add_handler(CommandHandler("start", start_command))
    
    # Handle PDF attachments (Document handler)
    application.add_handler(MessageHandler(filters.ATTACHMENT & filters.Document.ALL, handle_document))
    
    # Handle text questions (Text handler, excluding commands)
    application.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_question))

    # Run the bot
    # Note: Polling is simple for deployment, but Webhooks are better for scalability.
    application.run_polling(poll_interval=3)

if __name__ == "__main__":
    main()