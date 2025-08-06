import os
import streamlit as st
from dotenv import load_dotenv
import logging
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import Qdrant
from langchain.tools import tool
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode
from langchain.schema.messages import HumanMessage, SystemMessage
from typing import TypedDict, Annotated, Sequence
import operator
from langchain_core.messages import BaseMessage
from pyowm import OWM

# --- Environment and Logging Setup ---
# Load environment variables from .env file for local development
load_dotenv()

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# Set up LangSmith tracing using environment variables from .env
os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_PROJECT"] = os.getenv("LANGCHAIN_PROJECT", "assignment")
# Note: LANGCHAIN_API_KEY is read from the .env file by load_dotenv()

# Get the OpenWeatherMap API key
OPENWEATHERMAP_API_KEY = os.getenv("OPENWEATHERMAP_API_KEY")

logging.info("Starting AI Pipeline Application...")

# --- 1. Data Ingestion and Vectorization (RAG) ---
@st.cache_resource
def get_retriever():
    """
    Creates and returns a retriever for the PDF document.
    Caches the retriever to avoid reprocessing the PDF on every run.
    """
    if not os.path.exists("your_document.pdf"):
        logging.warning("your_document.pdf not found.")
        st.error("your_document.pdf not found. Please upload a PDF file.")
        return None

    try:
        logging.info("Loading and processing the PDF document.")
        loader = PyPDFLoader("your_document.pdf")
        documents = loader.load()
        logging.info(f"Loaded {len(documents)} pages from PDF.")
        
        # Check if documents have content
        total_content = sum(len(doc.page_content.strip()) for doc in documents)
        logging.info(f"Total content length: {total_content} characters")
        
        if total_content == 0:
            logging.error("PDF appears to be empty or contains no text")
            st.error("The PDF appears to be empty or contains no extractable text.")
            return None
        
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        splits = text_splitter.split_documents(documents)
        logging.info(f"Split PDF into {len(splits)} chunks.")
        
        # Check if splits have content
        non_empty_splits = [split for split in splits if split.page_content.strip()]
        logging.info(f"Non-empty splits: {len(non_empty_splits)}")
        
        if not non_empty_splits:
            logging.error("No non-empty splits found")
            st.error("Could not extract meaningful text from the PDF.")
            return None
        
        embeddings = OpenAIEmbeddings()
        vectorstore = Qdrant.from_documents(
            non_empty_splits,
            embeddings,
            location=":memory:",  # Local mode with in-memory storage
            collection_name="my_documents",
        )
        logging.info("Retriever created successfully.")
        return vectorstore.as_retriever()
    except Exception as e:
        logging.error(f"Failed to create retriever: {e}")
        st.error(f"Failed to process PDF: {e}")
        return None

# --- 2. Tool Definition ---
@tool
def get_weather(city: str):
    """Get the current weather for a given city."""
    logging.info(f"Executing get_weather tool for city: {city}")
    if not OPENWEATHERMAP_API_KEY:
        logging.error("OpenWeatherMap API key not set.")
        return "OpenWeatherMap API key not set."
    owm = OWM(OPENWEATHERMAP_API_KEY)
    mgr = owm.weather_manager()
    try:
        observation = mgr.weather_at_place(city)
        w = observation.weather
        result = f"The weather in {city} is {w.detailed_status} with a temperature of {w.temperature('celsius')['temp']}°C."
        logging.info(f"Weather result: {result}")
        return result
    except Exception as e:
        logging.error(f"Could not retrieve weather for {city}. Error: {e}")
        return f"Could not retrieve weather for {city}. Error: {e}"


@tool
def get_info_from_pdf(query: str):
    """Get information from the PDF document."""
    logging.info(f"Executing get_info_from_pdf tool with query: {query}")
    
    # First check if PDF exists
    if not os.path.exists("your_document.pdf"):
        logging.error("PDF file does not exist")
        return "PDF file not found. Please upload a PDF first."
    
    # Try to get retriever
    retriever = get_retriever()
    if not retriever:
        logging.error("Failed to create retriever")
        return "Failed to process the PDF. Please try uploading the PDF again."
    
    try:
        # Try to get documents with a more general query if specific query fails
        docs = retriever.get_relevant_documents(query)
        logging.info(f"Retrieved {len(docs)} documents for query: {query}")
        
        if docs:
            result = "\n".join([doc.page_content for doc in docs])
            logging.info(f"Successfully retrieved {len(docs)} documents from PDF.")
            return result
        else:
            # If no docs found, try with a more general query
            logging.info("No documents found for specific query, trying general query")
            general_docs = retriever.get_relevant_documents("content")
            if general_docs:
                result = "\n".join([doc.page_content for doc in general_docs])
                logging.info(f"Found {len(general_docs)} documents with general query")
                return f"Here's what I found in the PDF:\n\n{result}"
            else:
                logging.warning("No documents found even with general query")
                return "I couldn't find any content in the PDF. The PDF might be empty, corrupted, or contain only images without text."
                
    except Exception as e:
        logging.error(f"Error retrieving documents: {e}")
        return f"Error retrieving information from PDF: {e}"


tools = [get_weather, get_info_from_pdf]

# --- 3. LangGraph Implementation ---
class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], operator.add]

def should_continue(state):
    """
    Determines whether to continue with tool execution or end the graph.
    """
    messages = state['messages']
    last_message = messages[-1]
    if not last_message.tool_calls:
        logging.info("Decision: end tool execution.")
        return "end"
    else:
        logging.info("Decision: continue with tool execution.")
        return "continue"

def call_model(state):
    """
    Calls the language model to get the next action.
    """
    logging.info("Calling the language model.")
    messages = state['messages']
    model = ChatOpenAI(model="gpt-4o-mini", temperature=0).bind_tools(tools)
    response = model.invoke(messages)
    return {"messages": [response]}

# Define the graph
workflow = StateGraph(AgentState)
workflow.add_node("agent", call_model)
workflow.add_node("action", ToolNode(tools))
workflow.set_entry_point("agent")
workflow.add_conditional_edges(
    "agent",
    should_continue,
    {
        "continue": "action",
        "end": END,
    },
)
workflow.add_edge("action", "agent")
app = workflow.compile()
logging.info("LangGraph workflow compiled.")


# --- 4. Streamlit UI ---
st.title("AI Pipeline with LangGraph")
st.write("Ask me about the content of your PDF or get the current weather.")

if "messages" not in st.session_state:
    st.session_state.messages = []
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("What is up?"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            logging.info(f"Invoking workflow with prompt: {prompt}")
            system_prompt = (
                "You are an assistant that can answer questions about PDF content using the get_info_from_pdf tool, "
                "and provide weather information using the get_weather tool. "
                "If the user asks about the PDF, always use the get_info_from_pdf tool."
            )
            inputs = {
                "messages": [
                    SystemMessage(content=system_prompt),
                    HumanMessage(content=prompt)
                ]
            }
            response = app.invoke(inputs)
            message_content = response['messages'][-1].content
            st.markdown(message_content)
            st.session_state.messages.append({"role": "assistant", "content": message_content})
            logging.info(f"Assistant response: {message_content}")

# Add a file uploader to allow users to upload their own PDF
uploaded_file = st.sidebar.file_uploader("Upload your PDF", type="pdf")
if uploaded_file is not None:
    with open("your_document.pdf", "wb") as f:
        f.write(uploaded_file.getbuffer())
    st.sidebar.success("PDF uploaded successfully!")
    logging.info("A new PDF has been uploaded.")
    # Clear the cache to force the app to re-process the new PDF
    st.cache_resource.clear()

# Add a debug section in the sidebar
if st.sidebar.checkbox("Debug Info"):
    if os.path.exists("your_document.pdf"):
        st.sidebar.write("✅ PDF file exists")
        file_size = os.path.getsize("your_document.pdf")
        st.sidebar.write(f"📄 File size: {file_size} bytes")
        
        # Test PDF loading
        try:
            loader = PyPDFLoader("your_document.pdf")
            docs = loader.load()
            st.sidebar.write(f"📖 Pages loaded: {len(docs)}")
            if docs:
                content_preview = docs[0].page_content[:200].replace('\n', ' ')
                st.sidebar.write(f"📝 First page preview: {content_preview}...")
                
                # Show total content length
                total_chars = sum(len(doc.page_content) for doc in docs)
                st.sidebar.write(f"📊 Total characters: {total_chars}")
                
                # Test retriever
                retriever = get_retriever()
                if retriever:
                    st.sidebar.write("✅ Retriever created successfully")
                    test_docs = retriever.get_relevant_documents("test")
                    st.sidebar.write(f"🔍 Test query returned {len(test_docs)} documents")
                else:
                    st.sidebar.write("❌ Failed to create retriever")
            else:
                st.sidebar.write("❌ No pages loaded from PDF")
        except Exception as e:
            st.sidebar.write(f"❌ Error loading PDF: {e}")
    else:
        st.sidebar.write("❌ No PDF file found")