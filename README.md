# AI Pipeline with LangGraph

This project implements an AI pipeline using LangGraph, Streamlit, and LangChain that can:
- Answer questions about PDF documents using RAG (Retrieval-Augmented Generation)
- Get current weather information for any city
- Use LangSmith for tracing and monitoring

## Features

- **RAG Pipeline**: Upload and query PDF documents with intelligent text extraction
- **Weather Tool**: Get real-time weather information using OpenWeatherMap API
- **LangGraph Workflow**: Advanced reasoning with tool execution and state management
- **Streamlit UI**: Beautiful, interactive web interface with chat functionality
- **LangSmith Integration**: Monitor and trace your AI workflows
- **Debug Mode**: Built-in debugging tools to troubleshoot PDF processing

## Setup Instructions

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Set Up API Keys

Create a `.env` file in the project root with your API keys:

```
OPENAI_API_KEY="your-openai-api-key"
OPENWEATHERMAP_API_KEY="your-openweathermap-api-key"
LANGCHAIN_API_KEY="your-langsmith-api-key"
LANGCHAIN_PROJECT="your-project-name"
```

**Where to get the API keys:**

- **OpenAI API Key**: Get from [OpenAI Platform](https://platform.openai.com/api-keys)
- **OpenWeatherMap API Key**: Get from [OpenWeatherMap](https://openweathermap.org/api)
- **LangSmith API Key**: Get from [LangSmith](https://smith.langchain.com/)

### 3. Add a PDF Document

You have two options:
1. **Upload via UI**: Use the sidebar file uploader when running the app
2. **Place in project folder**: Name your PDF file `your_document.pdf` and place it in the project root

### 4. Run the Application

```bash
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`

## Usage

### Basic Usage

1. **Ask about your PDF**: Upload a PDF and ask questions about its content
2. **Get weather information**: Ask about the weather in any city
3. **Combined queries**: Ask complex questions that might require both tools

### Example Queries

**Weather Queries:**
- "What is the weather in New York?"
- "How's the weather in London today?"
- "Tell me the current weather conditions in Tokyo"

**PDF Document Queries:**
- "What are the main topics discussed in the PDF?"
- "Can you summarize the key points from the document?"
- "What does the document say about [specific topic]?"

**Combined Queries:**
- "Can you summarize the key points from the document and tell me the weather in London?"
- "What's the weather like in Paris, and also tell me about the main themes in the PDF?"

### Debug Features

The application includes a debug mode accessible from the sidebar:
- Check if PDF file exists and its size
- Verify PDF loading and text extraction
- Test retriever functionality
- Monitor content processing

## Project Structure

```
proj/
├── app.py              # Main Streamlit application with LangGraph workflow
├── requirements.txt    # Python dependencies
├── .env               # API keys (create this)
├── your_document.pdf  # Your PDF file (add this)
└── README.md         # This file
```

## Technical Details

### RAG Pipeline Implementation

- **Document Loading**: Uses PyPDFLoader for PDF text extraction
- **Text Splitting**: RecursiveCharacterTextSplitter with 1000 character chunks and 200 character overlap
- **Vector Storage**: Qdrant in-memory vector store with OpenAI embeddings
- **Retrieval**: Semantic search with configurable relevance scoring

### LangGraph Workflow

- **State Management**: TypedDict-based state with message history
- **Tool Execution**: Conditional tool calling based on AI decisions
- **Error Handling**: Graceful error handling for tool failures
- **Caching**: Streamlit caching for PDF processing optimization

### Weather Tool

- **API Integration**: OpenWeatherMap API for real-time weather data
- **Error Handling**: Comprehensive error handling for API failures
- **Temperature Units**: Celsius temperature reporting
- **Status Reporting**: Detailed weather status information

## Customization

### Change LangSmith Project Name

In `app.py`, you can modify the project name:
```python
os.environ["LANGCHAIN_PROJECT"] = os.getenv("LANGCHAIN_PROJECT", "your-project-name")
```

### Add More Tools

You can easily add more tools by:
1. Creating new functions with the `@tool` decorator
2. Adding them to the `tools` list in the application
3. The AI will automatically know how to use them

### Modify Text Splitting Parameters

In the `get_retriever()` function, you can adjust:
```python
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,  # Adjust chunk size
    chunk_overlap=200  # Adjust overlap
)
```

## Troubleshooting

### Common Issues

1. **API Key Errors**: 
   - Make sure all API keys are correctly set in `.env`
   - Verify API keys are valid and have sufficient credits

2. **PDF Processing Issues**:
   - Upload a PDF via the sidebar or place `your_document.pdf` in the project folder
   - Use the debug mode to check PDF processing status
   - Ensure PDF contains extractable text (not just images)

3. **Import Errors**: 
   - Run `pip install -r requirements.txt` to install all dependencies
   - Ensure you're using Python 3.8+ with a virtual environment

4. **Memory Issues**:
   - Large PDFs may cause memory issues
   - Consider reducing chunk size in text splitting
   - Monitor memory usage during processing

### Debug Mode

Enable debug mode in the sidebar to:
- Check PDF file status and size
- Verify text extraction success
- Test retriever functionality
- Monitor content processing steps

### Getting API Keys

- **OpenAI**: Sign up at [OpenAI Platform](https://platform.openai.com/) and create an API key
- **OpenWeatherMap**: Sign up at [OpenWeatherMap](https://openweathermap.org/) and get a free API key
- **LangSmith**: Sign up at [LangSmith](https://smith.langchain.com/) and get your API key

## Performance Optimization

### Caching Strategy

- PDF processing is cached using `@st.cache_resource`
- Vector store is created once and reused
- Cache is cleared when new PDF is uploaded

### Memory Management

- Uses in-memory Qdrant for development
- Consider persistent storage for production
- Monitor memory usage with large documents

## Next Steps

- Add support for more document types (Word, Excel, etc.)
- Implement conversation memory and chat history
- Add more specialized tools (web search, calculator, etc.)
- Deploy to Streamlit Cloud or other platforms
- Add authentication and user management
- Implement document preprocessing and cleaning
- Add support for multiple documents simultaneously

## Contributing

Feel free to contribute to this project by:
- Adding new tools and functionality
- Improving error handling and user experience
- Enhancing documentation and examples
- Reporting bugs and suggesting features

## License

This project is open source and available under the MIT License. 