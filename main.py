"""
CV Analyzer & Career Coach - Fully Dynamic Text-Only Analysis
FastAPI + Gemini (No Vector Store, No Embedding)
All configurations from environment variables - No hardcoded values
"""

import os
import tempfile
import re
import asyncio
import json
import uuid
from typing import List, Optional, Dict,Set
from fastapi import WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
from dotenv import load_dotenv

load_dotenv()

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from langchain_google_genai import ChatGoogleGenerativeAI
import PyPDF2
import docx

# Pydantic models for request/response
class CVAnalysisRequest(BaseModel):
    analysis_type: str
    question: Optional[str] = None
    job_description: Optional[str] = None
    experience_level: Optional[str] = None
    target_role: Optional[str] = None
    time_horizon: Optional[str] = None

class ATSAnalysisResponse(BaseModel):
    ats_score: int
    analysis_summary: str
    missing_keywords: List[str]
    format_recommendations: List[str]
    content_recommendations: List[str]

class CareerPlanResponse(BaseModel):
    career_path: str
    short_term_goals: List[str]
    medium_term_goals: List[str]
    long_term_goals: List[str]
    skill_recommendations: List[str]
    certification_suggestions: List[str]

class RoadmapResponse(BaseModel):
    roadmap_title: str
    roadmap_content: str
    phases: List[dict]
    total_duration: str
    difficulty_level: str
    prerequisites: List[str]

class GeneralChatResponse(BaseModel):
    answer: str
    category: str
    related_suggestions: List[str]

def is_ats_intent(text: str) -> bool:
    if not text:
        return False
    lowered = text.lower()
    keywords = [
        "ats", "applicant tracking", "skor", "score", "puan", "uyum", "compatibility",
        "ats puan", "ats score", "ats skor", "ats uygun", "ats check", "ats checker"
    ]
    return any(k in lowered for k in keywords)

def compute_ats_score(missing_keywords: List[str], format_recommendations: List[str], content_recommendations: List[str]) -> int:
    try:
        # Sadece ilk 5 missing keyword'ü cezalandır
        critical_missing = (missing_keywords or [])[:5]
        missing_penalty = len(critical_missing) * 2  # Max -10
        
        format_penalty = min(len(format_recommendations or []) * 2, 6)  # Max -6
        content_penalty = min(len(content_recommendations or []) * 3, 9)  # Max -9
        
        base_score = 80  # Daha yüksek başlangıç
        final_score = base_score - (missing_penalty + format_penalty + content_penalty)
        
        return max(70, min(95, final_score))  # 70-95 arası
    except Exception:
        return 80
# Feedback models
class FeedbackRequest(BaseModel):
    type: Optional[str] = None
    message: str
    timestamp: Optional[str] = None

class FeedbackResponse(BaseModel):
    status: str
    received: Dict[str, Optional[str]]

# Global variables - Simple in-memory storage
cv_text = None
cv_filename = None
llm = None

class ConfigManager:
    """Dynamic configuration manager - all values from environment"""
    
    @staticmethod
    def get_str(key: str, default: str = "") -> str:
        return os.getenv(key, default)
    
    @staticmethod
    def get_int(key: str, default: int = 0) -> int:
        try:
            return int(os.getenv(key, str(default)))
        except (ValueError, TypeError):
            return default
    
    @staticmethod
    def get_float(key: str, default: float = 0.0) -> float:
        try:
            return float(os.getenv(key, str(default)))
        except (ValueError, TypeError):
            return default
    
    @staticmethod
    def get_bool(key: str, default: bool = False) -> bool:
        return os.getenv(key, str(default)).lower() in ['true', '1', 'yes', 'on']
    
    @staticmethod
    def get_list(key: str, default: List[str] = None, separator: str = ",") -> List[str]:
        if default is None:
            default = []
        value = os.getenv(key, "")
        if not value:
            return default
        return [item.strip() for item in value.split(separator) if item.strip()]

config = ConfigManager()

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize and cleanup the application"""
    startup_message = config.get_str("STARTUP_MESSAGE", "Starting CV Career Coach (Text-Only Analysis)...")
    print(startup_message)
    
    global llm
    
    # Get API key from environment
    api_key = config.get_str("GOOGLE_API_KEY")
    api_key_env_name = config.get_str("API_KEY_ENV_NAME", "GOOGLE_API_KEY")
    
    if not api_key:
        error_msg = config.get_str("API_KEY_ERROR_MESSAGE", 
            f"Make sure you have a .env file with {api_key_env_name}=your-key")
        print(error_msg)
        return

    try:
        # Set environment variable
        os.environ[api_key_env_name] = api_key

        # Initialize Gemini LLM with dynamic configuration
        llm = ChatGoogleGenerativeAI(
            model=config.get_str("GEMINI_MODEL", "gemini-1.5-flash"),
            temperature=config.get_float("GEMINI_TEMPERATURE", 0.7),
            max_tokens=config.get_int("GEMINI_MAX_TOKENS", 2048)
        )
        
        success_msg = config.get_str("LLM_INIT_SUCCESS_MESSAGE", 
            "Gemini LLM initialized successfully (Text-Only Mode)")
        print(f"✅ {success_msg}")

    except Exception as e:
        error_msg = config.get_str("LLM_INIT_ERROR_MESSAGE", 
            "Error initializing Gemini components")
        print(f"❌ {error_msg}: {e}")
        if config.get_bool("SHOW_FULL_TRACEBACK", True):
            import traceback
            print(f"Full traceback: {traceback.format_exc()}")

    yield

# Initialize FastAPI app with dynamic configuration
app = FastAPI(
    title=config.get_str("APP_TITLE", "CV Career Coach"), 
    description=config.get_str("APP_DESCRIPTION", "CV Analysis and Career Planning System"),
    version=config.get_str("APP_VERSION", "1.0.0"),
    lifespan=lifespan
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
# WebSocket connection manager
class ConnectionManager:
    def __init__(self):
        self.active_connections: Dict[str, WebSocket] = {}
        self.user_sessions: Dict[str, str] = {}  # websocket_id -> user_id

    async def connect(self, websocket: WebSocket, client_id: str):
        await websocket.accept()
        self.active_connections[client_id] = websocket
        print(f"🔌 WebSocket connected: {client_id}")
        
        # Send welcome message
        await self.send_personal_message({
            "type": "connection_established",
            "message": "Connected to CV Career Coach",
            "client_id": client_id
        }, client_id)

    def disconnect(self, client_id: str):
        if client_id in self.active_connections:
            del self.active_connections[client_id]
            print(f"🔌 WebSocket disconnected: {client_id}")

    async def send_personal_message(self, message: dict, client_id: str):
        if client_id in self.active_connections:
            try:
                await self.active_connections[client_id].send_text(json.dumps(message))
            except Exception as e:
                print(f"❌ Error sending message to {client_id}: {e}")
                # Remove dead connection
                self.disconnect(client_id)

    async def broadcast(self, message: dict):
        disconnected_clients = []
        for client_id, connection in self.active_connections.items():
            try:
                await connection.send_text(json.dumps(message))
            except:
                disconnected_clients.append(client_id)
        
        # Clean up dead connections
        for client_id in disconnected_clients:
            self.disconnect(client_id)

# Global connection manager
manager = ConnectionManager()
@app.get("/")
async def root():
    """Serve the main page with file upload and chat interface"""
    try:
        template_dir = config.get_str("TEMPLATE_DIR", "templates")
        template_file = config.get_str("TEMPLATE_FILE", "index.html")
        html_file_path = os.path.join(os.path.dirname(__file__), template_dir, template_file)
        
        encoding = config.get_str("HTML_FILE_ENCODING", "utf-8")
        with open(html_file_path, "r", encoding=encoding) as f:
            html_content = f.read()
        return HTMLResponse(content=html_content)
    except FileNotFoundError:
        app_name = config.get_str("APP_TITLE", "CV Career Coach")
        error_template = config.get_str("ERROR_TEMPLATE", """
        <html>
            <body style="font-family: Arial; text-align: center; margin-top: 100px;">
                <h1>🚨 Template Error - {app_name}</h1>
                <p>The template file '{template_dir}/{template_file}' was not found.</p>
                <p>Please make sure the templates directory exists and contains the required HTML file.</p>
            </body>
        </html>
        """)
        error_html = error_template.format(
            app_name=app_name,
            template_dir=template_dir,
            template_file=template_file
        )
        return HTMLResponse(content=error_html, status_code=500)

@app.post("/upload-cv")
async def upload_cv(file: UploadFile = File(...)):
    """Upload and process a CV for text-only analysis"""
    
    upload_start_msg = config.get_str("UPLOAD_START_MESSAGE", "Starting CV upload process for: {filename}")
    print(upload_start_msg.format(filename=file.filename))
    
    # Check if LLM is initialized
    if llm is None:
        error_msg = config.get_str("LLM_NOT_INITIALIZED_ERROR", 
            "AI components not initialized. Check your API key.")
        print(error_msg)
        raise HTTPException(status_code=500, detail=error_msg)
    
    # Get supported file types from environment
    supported_extensions = config.get_list("SUPPORTED_FILE_EXTENSIONS", [".pdf", ".txt", ".docx"])
    file_extension = os.path.splitext(file.filename)[1].lower()
    
    if file_extension not in supported_extensions:
        error_msg = config.get_str("UNSUPPORTED_FILE_TYPE_ERROR", 
            "Unsupported file type. Supported: {extensions}")
        print(f"Unsupported file type: {file_extension}")
        raise HTTPException(
            status_code=400, 
            detail=error_msg.format(extensions=supported_extensions)
        )
    
    file_type_ok_msg = config.get_str("FILE_TYPE_OK_MESSAGE", "File type {extension} is supported")
    print(file_type_ok_msg.format(extension=file_extension))
    
    tmp_file_path = None
    
    try:
        temp_save_msg = config.get_str("TEMP_SAVE_MESSAGE", "Saving uploaded CV temporarily...")
        print(temp_save_msg)
        
        # Save uploaded file temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix=file_extension) as tmp_file:
            content = await file.read()
            tmp_file.write(content)
            tmp_file_path = tmp_file.name
        
        temp_saved_msg = config.get_str("TEMP_SAVED_MESSAGE", "CV saved to: {path}")
        print(temp_saved_msg.format(path=tmp_file_path))
        
        extract_msg = config.get_str("EXTRACT_TEXT_MESSAGE", "Extracting text from CV...")
        print(extract_msg)
        
        # Extract text from the CV file
        extracted_text = extract_text_from_file(tmp_file_path, file.filename, file_extension)
        
        if not extracted_text or not extracted_text.strip():
            no_content_error = config.get_str("NO_CONTENT_ERROR", 
                "No text content could be extracted from the CV file")
            print(no_content_error)
            raise Exception(no_content_error)
        
        # Store CV text globally (in-memory)
        global cv_text, cv_filename
        cv_text = extracted_text
        cv_filename = file.filename
        
        success_msg = config.get_str("CV_STORED_MESSAGE", "CV text stored in memory successfully")
        print(f"✅ {success_msg}")
        
        # Clean up temporary file
        os.unlink(tmp_file_path)
        cleanup_msg = config.get_str("CLEANUP_MESSAGE", "Cleanup completed")
        print(f"🧹 {cleanup_msg}")
        
        return {
            "message": config.get_str("UPLOAD_SUCCESS_MESSAGE", 
                "Successfully processed CV: {filename}").format(filename=file.filename),
            "text_length": len(extracted_text),
            "file_type": file_extension,
            "ready_for_analysis": True,
            "analysis_mode": config.get_str("ANALYSIS_MODE", "text_only")
        }
        
    except Exception as e:
        error_during_processing = config.get_str("PROCESSING_ERROR_MESSAGE", 
            "Error processing CV: {error}")
        
        if config.get_bool("SHOW_FULL_TRACEBACK", True):
            import traceback
            print(f"❌ Full traceback: {traceback.format_exc()}")
        
        # Clean up temporary file if it exists
        if tmp_file_path and os.path.exists(tmp_file_path):
            try:
                os.unlink(tmp_file_path)
                cleanup_after_error_msg = config.get_str("CLEANUP_AFTER_ERROR_MESSAGE", 
                    "Cleaned up temporary file after error")
                print(f"🧹 {cleanup_after_error_msg}")
            except Exception as cleanup_error:
                cleanup_failed_msg = config.get_str("CLEANUP_FAILED_MESSAGE", 
                    "Could not clean up temp file: {error}")
                print(f"❌ {cleanup_failed_msg.format(error=cleanup_error)}")
        
        raise HTTPException(status_code=500, detail=error_during_processing.format(error=str(e)))

def extract_text_from_file(file_path: str, filename: str, file_extension: str) -> str:
    """Extract text from different file types and return as string"""
    
    extract_start_msg = config.get_str("EXTRACT_START_MESSAGE", 
        "Extracting text from {extension} file: {filename}")
    print(extract_start_msg.format(extension=file_extension, filename=filename))
    
    text = ""
    
    try:
        if file_extension == '.pdf':
            pdf_process_msg = config.get_str("PDF_PROCESS_MESSAGE", "Processing PDF CV...")
            print(pdf_process_msg)
            
            with open(file_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                pages_found_msg = config.get_str("PDF_PAGES_MESSAGE", "PDF has {count} pages")
                print(pages_found_msg.format(count=len(pdf_reader.pages)))
                
                for i, page in enumerate(pdf_reader.pages):
                    page_text = page.extract_text()
                    text += page_text + "\n"
                    
                    page_extracted_msg = config.get_str("PAGE_EXTRACTED_MESSAGE", 
                        "Extracted text from page {page}: {chars} characters")
                    print(page_extracted_msg.format(page=i+1, chars=len(page_text)))
                
                if text.strip():
                    pdf_success_msg = config.get_str("PDF_SUCCESS_MESSAGE", 
                        "Created CV document with {chars} characters")
                    print(f"✅ {pdf_success_msg.format(chars=len(text))}")
                else:
                    pdf_no_text_msg = config.get_str("PDF_NO_TEXT_MESSAGE", 
                        "No text extracted from PDF CV")
                    print(f"❌ {pdf_no_text_msg}")
                
        elif file_extension == '.txt':
            txt_process_msg = config.get_str("TXT_PROCESS_MESSAGE", "Processing text CV...")
            print(txt_process_msg)
            
            encoding = config.get_str("TEXT_FILE_ENCODING", "utf-8")
            with open(file_path, 'r', encoding=encoding) as file:
                text = file.read()
                
                txt_read_msg = config.get_str("TXT_READ_MESSAGE", 
                    "Read {chars} characters from text CV")
                print(txt_read_msg.format(chars=len(text)))
                
                if not text.strip():
                    txt_empty_msg = config.get_str("TXT_EMPTY_MESSAGE", "Text CV file is empty")
                    print(f"❌ {txt_empty_msg}")
                
        elif file_extension == '.docx':
            docx_process_msg = config.get_str("DOCX_PROCESS_MESSAGE", "Processing Word CV...")
            print(docx_process_msg)
            
            doc = docx.Document(file_path)
            docx_paragraphs_msg = config.get_str("DOCX_PARAGRAPHS_MESSAGE", 
                "Document has {count} paragraphs")
            print(docx_paragraphs_msg.format(count=len(doc.paragraphs)))
            
            for i, paragraph in enumerate(doc.paragraphs):
                para_text = paragraph.text
                text += para_text + "\n"
                
                if para_text.strip():
                    para_extracted_msg = config.get_str("PARA_EXTRACTED_MESSAGE", 
                        "Paragraph {num}: {chars} characters")
                    print(para_extracted_msg.format(num=i+1, chars=len(para_text)))
            
            if text.strip():
                docx_success_msg = config.get_str("DOCX_SUCCESS_MESSAGE", 
                    "Created CV document with {chars} characters")
                print(f"✅ {docx_success_msg.format(chars=len(text))}")
            else:
                docx_no_text_msg = config.get_str("DOCX_NO_TEXT_MESSAGE", 
                    "No text extracted from Word CV")
                print(f"❌ {docx_no_text_msg}")
        
        return text.strip()
            
    except Exception as e:
        extraction_error = config.get_str("EXTRACTION_ERROR_MESSAGE", 
            "Error reading {extension} CV file: {error}")
        raise Exception(extraction_error.format(extension=file_extension, error=str(e)))

def build_analysis_prompt(request: CVAnalysisRequest, cv_text: str) -> str:
    """Build dynamic analysis prompt based on request and configuration"""
    
    # Get base prompts from environment
    base_prompts = {
        "ats_check": config.get_str("ATS_ANALYSIS_PROMPT", 
            "Analyze this CV for ATS compatibility. Provide a score from 0-100 and detailed recommendations."),
        "career_planning": config.get_str("CAREER_PLANNING_PROMPT", 
            "Based on this CV, create a comprehensive career development plan."),
        "roadmap": config.get_str("ROADMAP_CREATION_PROMPT", 
            "Create a detailed learning roadmap with phases and timelines."),
        "general_chat": config.get_str("CHAT_CONTEXT_PROMPT", 
            "You are a professional career coach. Answer questions about the CV.")
    }
    
    base_prompt = base_prompts.get(request.analysis_type, base_prompts["general_chat"])
    
    # Build context sections
    prompt_parts = [base_prompt]
    
    # Add CV text
    cv_section_template = config.get_str("CV_SECTION_TEMPLATE", "\n\nCV Content:\n{cv_text}")
    prompt_parts.append(cv_section_template.format(cv_text=cv_text))
    
    # Add job description if provided
    if request.job_description:
        job_desc_template = config.get_str("JOB_DESC_TEMPLATE", 
            "\n\nJob Description to match against:\n{job_description}")
        prompt_parts.append(job_desc_template.format(job_description=request.job_description))
    
    # Add target role if provided
    if request.target_role:
        target_role_template = config.get_str("TARGET_ROLE_TEMPLATE", 
            "\n\nTarget Role: {target_role}")
        prompt_parts.append(target_role_template.format(target_role=request.target_role))
    
    # Add experience level context
    if request.experience_level:
        exp_context_key = f"EXPERIENCE_LEVEL_{request.experience_level.upper()}_CONTEXT"
        exp_context = config.get_str(exp_context_key, 
            f"Consider this is for a {request.experience_level} level position.")
        exp_template = config.get_str("EXPERIENCE_CONTEXT_TEMPLATE", "\n\n{context}")
        prompt_parts.append(exp_template.format(context=exp_context))
    
    # Add time horizon context
    if request.time_horizon:
        time_context_key = f"TIME_HORIZON_{request.time_horizon.upper()}_CONTEXT"
        time_context = config.get_str(time_context_key, 
            f"Focus on a {request.time_horizon.replace('_', ' ')} timeframe.")
        time_template = config.get_str("TIME_CONTEXT_TEMPLATE", "\n\n{context}")
        prompt_parts.append(time_template.format(context=time_context))
    
    # Add question for chat
    if request.question:
        question_template = config.get_str("QUESTION_TEMPLATE", "\n\nUser Question: {question}")
        prompt_parts.append(question_template.format(question=request.question))
    
    # Add output format instructions
    output_format_key = f"{request.analysis_type.upper()}_OUTPUT_FORMAT"
    output_format = config.get_str(output_format_key, "")
    if output_format:
        format_template = config.get_str("OUTPUT_FORMAT_TEMPLATE", "\n\nOutput Format:\n{format}")
        prompt_parts.append(format_template.format(format=output_format))
    else:
        # Default formatting guidance to improve readability
        base_default = config.get_str(
            "DEFAULT_FORMAT_INSTRUCTION",
            (
                "Format in Markdown with clear section headings (###), bullet lists (-) and numbered steps (1.), "
                "short paragraphs, and relevant emojis in headings. Avoid dense text."
            ),
        )
        # Per-analysis suggestions
        schema_by_type = {
            "ats_check": (
                "### 📊 Overview\n"
                "- Brief summary\n\n"
                "### ✅ Strengths\n- ...\n\n"
                "### ⚠️ Areas for Improvement\n- ...\n\n"
                "### ✕ Critical Issues\n- ...\n\n"
                "### 🔑 Missing Keywords\n- ...\n"
            ),
            "career_planning": (
                "### 🎯 Career Path\n- Target role, timeline\n\n"
                "### 📌 Short-Term (0-3m)\n1. ...\n2. ...\n\n"
                "### 🚀 Mid-Term (3-12m)\n1. ...\n2. ...\n\n"
                "### 🧭 Long-Term (12m+)\n1. ...\n2. ...\n\n"
                "### 🧠 Skills to Build\n- ...\n\n"
                "### 📜 Certifications\n- ...\n"
            ),
            "roadmap": (
                "### 🗺️ Roadmap Title\n- ...\n\n"
                "### Phase 1: ...\n- Goals\n- Resources\n- Milestones\n\n"
                "### Phase 2: ...\n- Goals\n- Resources\n- Milestones\n\n"
                "### ⏱️ Total Duration & Difficulty\n- Duration: ...\n- Level: ...\n\n"
                "### ✅ Prerequisites\n- ...\n"
            ),
            "general_chat": (
                "### 💬 Answer\n- ...\n\n"
                "### 🔍 Reasoning\n- ...\n\n"
                "### ➕ Suggestions\n- ...\n"
            ),
        }
        schema = schema_by_type.get(request.analysis_type, schema_by_type["general_chat"])
        # For ATS specifically, request strict JSON alongside readable text
        if request.analysis_type == "ats_check":
            json_schema = (
                "\n\nAdditionally, return a strict JSON block on a new line with the key 'structured':\n"
                "{\"structured\": {\"score\": <70-95 integer>, \"missing_keywords\": [<MAX 5 keywords>], \"format_issues\": [<MAX 3 issues>], \"content_issues\": [<MAX 3 issues>]}}\n"
                "CRITICAL: Only list ESSENTIAL missing keywords (max 5), not every possible technology. Focus on CRITICAL gaps only."
            )
            prompt_parts.append("\n\nOutput Format:\n" + base_default + "\n\n" + schema + json_schema)
        else:
            prompt_parts.append("\n\nOutput Format:\n" + base_default + "\n\n" + schema)
    
    return "".join(prompt_parts)

def parse_ats_response(response_text: str) -> tuple:
    """Parse ATS analysis response to extract structured data"""
    
    # Try JSON extraction first for reliable scoring and reasons
    try:
        # Look for a JSON object containing key 'structured'
        json_start = response_text.find('{')
        json_end = response_text.rfind('}')
        if json_start != -1 and json_end != -1 and json_end > json_start:
            maybe_json = response_text[json_start:json_end+1]
            data = json.loads(maybe_json)
            if isinstance(data, dict) and 'structured' in data:
                s = data['structured'] or {}
                missing_keywords = list(s.get('missing_keywords', []))
                format_recommendations = list(s.get('format_issues', []))
                content_recommendations = list(s.get('content_issues', []))
                # If explanations present, append to content recommendations
                explanations = s.get('explanations', []) or []
                content_recommendations.extend([str(e) for e in explanations if e])
                # Prefer deterministic compute if score missing or out of range
                json_score = s.get('score', None)
                if isinstance(json_score, int) and 0 <= json_score <= 100:
                    score = json_score
                else:
                    score = compute_ats_score(missing_keywords, format_recommendations, content_recommendations)
                return score, missing_keywords, format_recommendations, content_recommendations
    except Exception:
        pass

    # Extract ATS score using configurable patterns
    score_patterns = config.get_list("ATS_SCORE_PATTERNS", [
        r"(\d+)\/100", r"(\d+)%", r"score.*?(\d+)", r"rating.*?(\d+)"
    ])
    
    ats_score = config.get_int("DEFAULT_ATS_SCORE", 75)
    
    for pattern in score_patterns:
        match = re.search(pattern, response_text, re.IGNORECASE)
        if match:
            try:
                ats_score = int(match.group(1))
                break
            except (ValueError, IndexError):
                continue
    
    # Extract keywords, recommendations etc. based on configurable patterns
    keywords_pattern = config.get_str("MISSING_KEYWORDS_PATTERN", 
        r"missing.*?keywords?.*?[:](.*?)(?:\n\n|\n[A-Z]|$)")
    format_pattern = config.get_str("FORMAT_RECOMMENDATIONS_PATTERN", 
        r"format.*?recommendations?.*?[:](.*?)(?:\n\n|\n[A-Z]|$)")
    content_pattern = config.get_str("CONTENT_RECOMMENDATIONS_PATTERN", 
        r"content.*?recommendations?.*?[:](.*?)(?:\n\n|\n[A-Z]|$)")
    
    missing_keywords = []
    format_recommendations = []
    content_recommendations = []
    
    # Try to extract structured data (simplified - could be more sophisticated)
    keywords_match = re.search(keywords_pattern, response_text, re.IGNORECASE | re.DOTALL)
    if keywords_match:
        keywords_text = keywords_match.group(1).strip()
        missing_keywords = [k.strip() for k in keywords_text.split(",") if k.strip()]
    
    return ats_score, missing_keywords, format_recommendations, content_recommendations

@app.post("/analyze-cv", response_model=ATSAnalysisResponse)
async def analyze_cv_for_ats(request: CVAnalysisRequest):
    """Analyze CV for ATS compatibility using text-only approach"""
    
    # Check if components are ready
    if llm is None:
        error_msg = config.get_str("AI_NOT_INITIALIZED_ERROR", 
            "AI components not initialized. Check your API key.")
        raise HTTPException(status_code=500, detail=error_msg)
    
    if cv_text is None:
        no_cv_error = config.get_str("NO_CV_UPLOADED_ERROR", 
            "No CV uploaded yet. Please upload a CV first.")
        raise HTTPException(status_code=400, detail=no_cv_error)
    
    if request.analysis_type != "ats_check":
        wrong_endpoint_error = config.get_str("WRONG_ENDPOINT_ERROR", 
            "This endpoint is for ATS analysis only.")
        raise HTTPException(status_code=400, detail=wrong_endpoint_error)
    
    try:
        # Build dynamic prompt
        prompt = build_analysis_prompt(request, cv_text)
        
        analysis_start_msg = config.get_str("ANALYSIS_START_MESSAGE", 
            "Starting ATS analysis...")
        print(analysis_start_msg)
        
        # Single API call for analysis
        result = llm.invoke(prompt)
        response_text = result.content if hasattr(result, 'content') else str(result)
        
        # Parse response to extract structured data
        ats_score, missing_keywords, format_recs, content_recs = parse_ats_response(response_text)
        
        analysis_complete_msg = config.get_str("ANALYSIS_COMPLETE_MESSAGE", 
            "ATS analysis completed successfully")
        print(f"✅ {analysis_complete_msg}")
        
        return ATSAnalysisResponse(
            ats_score=min(max(ats_score, 0), 100),  # Ensure score is between 0-100
            analysis_summary=response_text,
            missing_keywords=missing_keywords,
            format_recommendations=format_recs,
            content_recommendations=content_recs
        )
        
    except Exception as e:
        analysis_error = config.get_str("ANALYSIS_ERROR_MESSAGE", 
            "Error during ATS analysis: {error}")
        raise HTTPException(status_code=500, detail=analysis_error.format(error=str(e)))

@app.post("/career-planning", response_model=CareerPlanResponse)
async def create_career_plan(request: CVAnalysisRequest):
    """Generate career planning recommendations using text-only approach"""
    
    if llm is None:
        error_msg = config.get_str("AI_NOT_INITIALIZED_ERROR", 
            "AI components not initialized. Check your API key.")
        raise HTTPException(status_code=500, detail=error_msg)
    
    if cv_text is None:
        no_cv_error = config.get_str("NO_CV_UPLOADED_ERROR", 
            "No CV uploaded yet. Please upload a CV first.")
        raise HTTPException(status_code=400, detail=no_cv_error)
    
    if request.analysis_type != "career_planning":
        wrong_endpoint_error = config.get_str("WRONG_ENDPOINT_ERROR", 
            "This endpoint is for career planning only.")
        raise HTTPException(status_code=400, detail=wrong_endpoint_error)
    
    try:
        # Build dynamic prompt
        prompt = build_analysis_prompt(request, cv_text)
        
        planning_start_msg = config.get_str("PLANNING_START_MESSAGE", 
            "Starting career planning analysis...")
        print(planning_start_msg)
        
        # Single API call for analysis
        result = llm.invoke(prompt)
        career_text = result.content if hasattr(result, 'content') else str(result)
        
        planning_complete_msg = config.get_str("PLANNING_COMPLETE_MESSAGE", 
            "Career planning completed successfully")
        print(f"✅ {planning_complete_msg}")
        
        return CareerPlanResponse(
            career_path=career_text,
            short_term_goals=[],  # Would be parsed from AI response with additional logic
            medium_term_goals=[],  # Would be parsed from AI response with additional logic
            long_term_goals=[],  # Would be parsed from AI response with additional logic
            skill_recommendations=[],  # Would be parsed from AI response with additional logic
            certification_suggestions=[]  # Would be parsed from AI response with additional logic
        )
        
    except Exception as e:
        planning_error = config.get_str("PLANNING_ERROR_MESSAGE", 
            "Error during career planning: {error}")
        raise HTTPException(status_code=500, detail=planning_error.format(error=str(e)))

def detect_user_profile(cv_text: str) -> str:
    """Türkçe destekli gelişmiş profil tespiti"""
    
    scores = {
        'student_score': 0,
        'professional_score': 0
    }
    
    # Güçlü öğrenci göstergeleri (Türkçe + İngilizce)
    strong_student = [
        # Türkçe
        'halen öğrenciyim', 'son sınıf', 'mezuniyet bekleniyor', 'tez yazıyorum',
        'üniversite öğrencisi', 'lisans öğrencisi', 'yüksek lisans öğrencisi',
        'okul devam ediyor', 'eğitime devam', 'mezun olacağım',
        
        # İngilizce
        'currently studying', 'final year', 'graduation expected', 
        'thesis in progress', 'undergraduate student'
    ]
    
    # Orta seviye öğrenci göstergeleri
    medium_student = [
        'öğrenci', 'student', 'üniversite', 'university', 'lisans', 'bachelor',
        'yüksek lisans', 'master', 'akademik', 'academic', 'tez', 'thesis',
        'dönem', 'semester', 'ders', 'course', 'sınav', 'exam'
    ]
    
    # Güçlü profesyonel göstergeleri
    strong_professional = [
        # Türkçe
        'şirkette çalışıyorum', 'iş deneyimi', 'mevcut pozisyon', 'kariyer geçmişi',
        'yönetici', 'müdür', 'koordinatör', 'uzman', 'senior', 'takım lideri',
        'proje yöneticisi', 'departman', 'şirket', 'kurum', 'işveren',
        
        # İngilizce  
        'work experience', 'currently employed', 'working at', 'manager',
        'senior', 'lead', 'supervisor', 'coordinator', 'specialist'
    ]
    
    # Orta seviye profesyonel göstergeleri
    medium_professional = [
        'deneyim', 'experience', 'çalıştım', 'worked', 'görev', 'responsibility',
        'başarı', 'achievement', 'proje', 'project', 'ekip', 'team',
        'müşteri', 'client', 'satış', 'sales', 'pazarlama', 'marketing'
    ]
    
    cv_lower = cv_text.lower()
    
    # Güçlü göstergeler (ağırlık: 5)
    for keyword in strong_student:
        if keyword in cv_lower:
            scores['student_score'] += 5
            
    for keyword in strong_professional:
        if keyword in cv_lower:
            scores['professional_score'] += 5
    
    # Orta seviye göstergeler (ağırlık: 2)
    for keyword in medium_student:
        if keyword in cv_lower:
            scores['student_score'] += 2
            
    for keyword in medium_professional:
        if keyword in cv_lower:
            scores['professional_score'] += 2
    
    # Özel durumlar için ek kontroller
    
    # "X yıl deneyim" kontrolü - güçlü profesyonel işareti
    import re
    experience_pattern = r'(\d+)\s*(yıl|year).*?(deneyim|experience)'
    if re.search(experience_pattern, cv_lower):
        scores['professional_score'] += 8
    
    # "GPA" veya "Not Ortalaması" - öğrenci işareti
    if any(term in cv_lower for term in ['gpa', 'not ortalaması', 'ortalama:', 'cgpa']):
        scores['student_score'] += 3
    
    # Mezuniyet tarihi gelecekte mi kontrolü
    future_graduation = any(term in cv_lower for term in [
        '2024 mezunu', '2025 mezunu', 'mezuniyet: 2024', 'expected graduation'
    ])
    if future_graduation:
        scores['student_score'] += 6
    
    # Maaş/bordro bilgisi - profesyonel işareti
    if any(term in cv_lower for term in ['maaş', 'salary', 'bordro', 'ücret']):
        scores['professional_score'] += 4
    
    # Karar verme
    if scores['student_score'] > scores['professional_score']:
        return "edu_roadmap"
    elif scores['professional_score'] > scores['student_score']:
        return "career_roadmap"
    else:
        # Eşitlik durumunda varsayılan olarak profesyonel
        return "career_roadmap"


def build_student_roadmap_prompt(request: CVAnalysisRequest, cv_text: str) -> str:
    """Öğrenci odaklı roadmap prompt'u"""
    base = "Sen bir eğitim danışmanısın. Bu öğrencinin CV'sine göre akademik ve kariyer odaklı bir öğrenim yol haritası oluştur."
    
    return f"{base}\n\nÖğrenci CV'si:\n{cv_text}\n\nHedef: {request.target_role}\nSüre: {request.time_horizon}\n\nÖğrenci için uygun kurs, sertifika, proje ve staj önerilerini içeren detaylı bir plan hazırla."


def build_professional_roadmap_prompt(request: CVAnalysisRequest, cv_text: str) -> str:
    """Profesyonel odaklı roadmap prompt'u"""
    base = "Sen bir kariyer koçusun. Bu profesyonelin CV'sine göre kariyer gelişim yol haritası oluştur."
    
    return f"{base}\n\nProfesyonel CV'si:\n{cv_text}\n\nHedef Pozisyon: {request.target_role}\nZaman Çerçevesi: {request.time_horizon}\n\nMevcut pozisyondan hedef pozisyona geçiş için skill geliştirme, sertifikasyon ve kariyer adımlarını içeren plan hazırla."
@app.post("/create-roadmap", response_model=RoadmapResponse)
async def create_learning_roadmap(request: CVAnalysisRequest):
    """Generate a detailed learning roadmap using text-only approach"""
    
    if llm is None:
        error_msg = config.get_str("AI_NOT_INITIALIZED_ERROR", 
            "AI components not initialized. Check your API key.")
        raise HTTPException(status_code=500, detail=error_msg)
    
    if cv_text is None:
        no_cv_error = config.get_str("NO_CV_UPLOADED_ERROR", 
            "No CV uploaded yet. Please upload a CV first.")
        raise HTTPException(status_code=400, detail=no_cv_error)
    
    if request.analysis_type != "roadmap":
        wrong_endpoint_error = config.get_str("WRONG_ENDPOINT_ERROR", 
            "This endpoint is for roadmap creation only.")
        raise HTTPException(status_code=400, detail=wrong_endpoint_error)
  
    try:
        user_profile = detect_user_profile(cv_text)
        
        if user_profile == "edu_roadmap":
            prompt = build_student_roadmap_prompt(request, cv_text)
        else:
            prompt = build_professional_roadmap_prompt(request, cv_text)
        
        roadmap_start_msg = config.get_str("ROADMAP_START_MESSAGE", 
            "Starting roadmap creation...")
        print(roadmap_start_msg)
        
        # Single API call for analysis
        result = llm.invoke(prompt)
        roadmap_text = result.content if hasattr(result, 'content') else str(result)
        
           
        roadmap_complete_msg = config.get_str("ROADMAP_COMPLETE_MESSAGE", 
            "Roadmap creation completed successfully")
        print(f"✅ {roadmap_complete_msg}")
        
        # Build roadmap title dynamically
        title_template = config.get_str("ROADMAP_TITLE_TEMPLATE", 
            "Learning Roadmap - {target_role}")
        roadmap_title = title_template.format(
            target_role=request.target_role or config.get_str("DEFAULT_ROADMAP_TITLE", "Career Development")
        )
        
        return RoadmapResponse(
            roadmap_title=roadmap_title,
            roadmap_content=roadmap_text,
            phases=[],
            total_duration=request.time_horizon.replace('_', ' ') if request.time_horizon else config.get_str("DEFAULT_DURATION", "Flexible"),
            difficulty_level=request.experience_level or config.get_str("DEFAULT_DIFFICULTY", "adaptive"),
            prerequisites=[]
        )
        
    except Exception as e:
        roadmap_error = config.get_str("ROADMAP_ERROR_MESSAGE", 
            "Error creating roadmap: {error}")
        raise HTTPException(status_code=500, detail=roadmap_error.format(error=str(e)))
@app.post("/chat", response_model=GeneralChatResponse)
async def chat_with_cv(request: CVAnalysisRequest):
    """General chat using text-only approach"""
    
    if llm is None:
        error_msg = config.get_str("AI_NOT_INITIALIZED_ERROR", 
            "AI components not initialized. Check your API key.")
        raise HTTPException(status_code=500, detail=error_msg)
    
    if cv_text is None:
        no_cv_error = config.get_str("NO_CV_UPLOADED_ERROR", 
            "No CV uploaded yet. Please upload a CV first.")
        raise HTTPException(status_code=400, detail=no_cv_error)
    
    if not request.question:
        no_question_error = config.get_str("NO_QUESTION_ERROR", 
            "Question is required for chat.")
        raise HTTPException(status_code=400, detail=no_question_error)
    
    try:
        # If question is ATS-related, reuse ATS analysis pipeline for consistency
        if request.question and is_ats_intent(request.question):
            ats_prompt = build_analysis_prompt(CVAnalysisRequest(
                analysis_type="ats_check",
                job_description=request.job_description,
                experience_level=request.experience_level,
                target_role=request.target_role,
                time_horizon=request.time_horizon
            ), cv_text)
            result = llm.invoke(ats_prompt)
            response_text = result.content if hasattr(result, 'content') else str(result)
            ats_score, missing_keywords, format_recs, content_recs = parse_ats_response(response_text)
            answer_text = (
                f"ATS Score: {min(max(ats_score,0),100)}\n\n" + response_text
            )
        else:
            # General chat flow
            prompt = build_analysis_prompt(request, cv_text)
            chat_start_msg = config.get_str("CHAT_START_MESSAGE", 
                "Starting chat analysis...")
            print(chat_start_msg)
            result = llm.invoke(prompt)
            answer_text = result.content if hasattr(result, 'content') else str(result)
        
        # Categorize the response using dynamic keyword matching
        category = config.get_str("DEFAULT_CATEGORY", "general")
        technical_keywords = config.get_list("TECHNICAL_KEYWORDS", ["programming", "coding", "software"])
        career_keywords = config.get_list("CAREER_KEYWORDS", ["career", "promotion", "salary"])
        interview_keywords = config.get_list("INTERVIEW_KEYWORDS", ["interview", "questions", "preparation"])
        
        question_lower = request.question.lower()
        if any(keyword.strip() in question_lower for keyword in technical_keywords):
            category = config.get_str("TECHNICAL_CATEGORY_NAME", "technical")
        elif any(keyword.strip() in question_lower for keyword in career_keywords):
            category = config.get_str("CAREER_CATEGORY_NAME", "career_advice")
        elif any(keyword.strip() in question_lower for keyword in interview_keywords):
            category = config.get_str("INTERVIEW_CATEGORY_NAME", "interview_prep")
        
        chat_complete_msg = config.get_str("CHAT_COMPLETE_MESSAGE", 
            "Chat analysis completed successfully")
        print(f"✅ {chat_complete_msg}")
        
        return GeneralChatResponse(
            answer=answer_text,
            category=category,
            related_suggestions=[]  # Could be generated based on category and configuration
        )
        
    except Exception as e:
        chat_error = config.get_str("CHAT_ERROR_MESSAGE", 
            "Error during chat: {error}")
        raise HTTPException(status_code=500, detail=chat_error.format(error=str(e)))

@app.post("/feedback", response_model=FeedbackResponse)
async def submit_feedback(feedback: FeedbackRequest):
    """Accept simple feedback payload and return acknowledgment."""
    try:
        received = {
            "type": feedback.type,
            "message": feedback.message,
            "timestamp": feedback.timestamp
        }
        return FeedbackResponse(status="ok", received=received)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid feedback payload: {e}")

@app.websocket("/ws/{client_id}")
async def websocket_endpoint(websocket: WebSocket, client_id: str):
    await manager.connect(websocket, client_id)
    try:
        while True:
            data = await websocket.receive_text()
            message_data = json.loads(data)
            
            # Handle different message types
            await handle_websocket_message(message_data, client_id)
            
    except WebSocketDisconnect:
        manager.disconnect(client_id)
        print(f"🔌 Client {client_id} disconnected")
    except Exception as e:
        print(f"❌ WebSocket error: {e}")
        manager.disconnect(client_id)

async def handle_websocket_message(message: dict, client_id: str):
    """Handle incoming WebSocket messages"""
    message_type = message.get("type")
    
    if message_type == "ping":
        await manager.send_personal_message({
            "type": "pong",
            "timestamp": message.get("timestamp")
        }, client_id)
    
    elif message_type == "chat_message":
        # Handle real-time chat
        user_message = message.get("message", "")
        await handle_realtime_chat(user_message, client_id)
    
    elif message_type == "start_analysis":
        # Handle analysis requests
        analysis_type = message.get("analysis_type")
        await handle_realtime_analysis(analysis_type, message.get("data", {}), client_id)

async def handle_realtime_chat(message: str, client_id: str):
    """Handle real-time chat with progress updates"""
    try:
        # Send typing indicator
        await manager.send_personal_message({
            "type": "ai_typing",
            "message": "AI is thinking..."
        }, client_id)
        
        # Simulate AI processing with progress updates
        await asyncio.sleep(0.5)
        await manager.send_personal_message({
            "type": "ai_progress",
            "message": "Analyzing your question..."
        }, client_id)
        
        # Build prompt and get AI response (include CV context when available)
        if cv_text:
            prompt = (
                "You are a professional CV career coach. Use the user's CV content to answer.\n\n"
                f"CV Content:\n{cv_text}\n\n"
                f"User Question: {message}"
            )
        else:
            prompt = f"You are a professional CV career coach. Answer this question: {message}"
        
        if llm is None:
            raise Exception("AI system not initialized")
        
        # Get AI response
        result = llm.invoke(prompt)
        ai_response = result.content if hasattr(result, 'content') else str(result)
        
        # Send final response
        await manager.send_personal_message({
            "type": "chat_response",
            "message": ai_response,
            "timestamp": asyncio.get_event_loop().time()
        }, client_id)
        
    except Exception as e:
        await manager.send_personal_message({
            "type": "error",
            "message": f"Sorry, I encountered an error: {str(e)}"
        }, client_id)

async def handle_realtime_analysis(analysis_type: str, data: dict, client_id: str):
    """Handle real-time analysis with progress updates"""
    try:
        if analysis_type == "ats_analysis":
            await perform_realtime_ats_analysis(data, client_id)
        elif analysis_type == "career_planning":
            await perform_realtime_career_planning(data, client_id)
        elif analysis_type == "roadmap":
            await perform_realtime_roadmap(data, client_id)
        
    except Exception as e:
        await manager.send_personal_message({
            "type": "error",
            "message": f"Analysis error: {str(e)}"
        }, client_id)

async def perform_realtime_ats_analysis(data: dict, client_id: str):
    """Perform ATS analysis with real-time progress updates"""
    
    # Progress step 1
    await manager.send_personal_message({
        "type": "ats_analysis_progress",
        "step": 1,
        "message": "📄 Reading CV content...",
        "progress": 20
    }, client_id)
    await asyncio.sleep(1)
    
    # Progress step 2
    await manager.send_personal_message({
        "type": "ats_analysis_progress",
        "step": 2,
        "message": "🔍 Analyzing keywords and formatting...",
        "progress": 40
    }, client_id)
    await asyncio.sleep(1)
    
    # Progress step 3
    await manager.send_personal_message({
        "type": "ats_analysis_progress",
        "step": 3,
        "message": "⚡ Checking ATS compatibility...",
        "progress": 60
    }, client_id)
    await asyncio.sleep(1)
    
    # Progress step 4
    await manager.send_personal_message({
        "type": "ats_analysis_progress",
        "step": 4,
        "message": "📊 Generating recommendations...",
        "progress": 80
    }, client_id)
    await asyncio.sleep(1)
    
    # Final analysis
    if llm and cv_text:
        prompt = build_analysis_prompt(
            CVAnalysisRequest(analysis_type="ats_check", **data), 
            cv_text
        )
        result = llm.invoke(prompt)
        analysis_result = result.content if hasattr(result, 'content') else str(result)
        
        # Parse results
        ats_score, missing_keywords, format_recs, content_recs = parse_ats_response(analysis_result)
        
        # Send final results
        await manager.send_personal_message({
            "type": "ats_analysis_complete",
            "progress": 100,
            "results": {
                "score": ats_score,
                "analysis": analysis_result,
                "missing_keywords": missing_keywords,
                "format_recommendations": format_recs,
                "content_recommendations": content_recs
            }
        }, client_id)
    else:
        raise Exception("CV not uploaded or AI not available")

async def perform_realtime_career_planning(data: dict, client_id: str):
    """Perform career planning with real-time updates"""
    
    await manager.send_personal_message({
        "type": "career_planning_progress",
        "message": "🎯 Analyzing your current career position...",
        "progress": 25
    }, client_id)
    await asyncio.sleep(1)
    
    await manager.send_personal_message({
        "type": "career_planning_progress", 
        "message": "📈 Identifying growth opportunities...",
        "progress": 50
    }, client_id)
    await asyncio.sleep(1)
    
    await manager.send_personal_message({
        "type": "career_planning_progress",
        "message": "🚀 Creating personalized action plan...",
        "progress": 75
    }, client_id)
    await asyncio.sleep(1)
    
    if llm and cv_text:
        prompt = build_analysis_prompt(
            CVAnalysisRequest(analysis_type="career_planning", **data),
            cv_text
        )
        result = llm.invoke(prompt)
        career_plan = result.content if hasattr(result, 'content') else str(result)
        
        await manager.send_personal_message({
            "type": "career_planning_complete",
            "progress": 100,
            "results": {
                "career_path": career_plan,
                "recommendations": career_plan  # In a real app, you'd parse this
            }
        }, client_id)

async def perform_realtime_roadmap(data: dict, client_id: str):
    """Perform roadmap generation with real-time updates"""
    
    await manager.send_personal_message({
        "type": "roadmap_progress",
        "message": "🗺️ Analyzing your skill gaps...",
        "progress": 25
    }, client_id)
    await asyncio.sleep(1)
    
    await manager.send_personal_message({
        "type": "roadmap_progress",
        "message": "📚 Researching learning resources...",
        "progress": 50
    }, client_id)
    await asyncio.sleep(1)
    
    await manager.send_personal_message({
        "type": "roadmap_progress",
        "message": "⏰ Creating timeline and milestones...",
        "progress": 75
    }, client_id)
    await asyncio.sleep(1)
    
    if llm and cv_text:
        prompt = build_analysis_prompt(
            CVAnalysisRequest(analysis_type="roadmap", **data),
            cv_text
        )
        result = llm.invoke(prompt)
        roadmap_content = result.content if hasattr(result, 'content') else str(result)
        
        await manager.send_personal_message({
            "type": "roadmap_complete",
            "progress": 100,
            "results": {
                "roadmap": roadmap_content,
                "phases": []  # In a real app, you'd parse phases from the content
            }
        }, client_id)

@app.get("/health")
async def health_check():
    """Comprehensive health check endpoint with dynamic configuration"""
    template_dir = config.get_str("TEMPLATE_DIR", "templates")
    template_file = config.get_str("TEMPLATE_FILE", "index.html")
    template_path = os.path.join(os.path.dirname(__file__), template_dir, template_file)
    
    # Get health check configuration
    healthy_status = config.get_str("HEALTHY_STATUS", "healthy")
    degraded_status = config.get_str("DEGRADED_STATUS", "degraded")
    
    # Determine overall status
    is_healthy = llm is not None
    status = healthy_status if is_healthy else degraded_status
    
    # Get endpoints list from configuration
    default_endpoints = ["/upload-cv", "/analyze-cv", "/career-planning", "/create-roadmap", "/chat"]
    endpoints = config.get_list("AVAILABLE_ENDPOINTS", default_endpoints)
    
    return {
        "status": status,
        "app_name": config.get_str("APP_TITLE", "CV Career Coach"),
        "version": config.get_str("APP_VERSION", "1.0.0"),
        "analysis_mode": config.get_str("ANALYSIS_MODE", "text_only"),
        "gemini_llm_ready": llm is not None,
        "cv_uploaded": cv_text is not None,
        "cv_filename": cv_filename,
        "cv_length": len(cv_text) if cv_text else 0,
        "template_file_exists": os.path.exists(template_path),
        "available_endpoints": endpoints,
        "websocket_connections": len(manager.active_connections),
        "websocket_status": "active",
        "realtime_features": ["chat", "ats_analysis", "career_planning", "roadmap"],  
        "configuration": {
            "has_google_api_key": bool(config.get_str("GOOGLE_API_KEY")),
            "llm_model": config.get_str("GEMINI_MODEL", "gemini-1.5-flash"),
            "temperature": config.get_str("GEMINI_TEMPERATURE", "0.7"),
            "max_tokens": config.get_str("GEMINI_MAX_TOKENS", "2048"),
            "supported_files": config.get_list("SUPPORTED_FILE_EXTENSIONS", [".pdf", ".txt", ".docx"]),
            "text_encoding": config.get_str("TEXT_FILE_ENCODING", "utf-8"),
            "show_traceback": config.get_bool("SHOW_FULL_TRACEBACK", True)
        },
        "runtime_info": {
            "cv_in_memory": cv_text is not None,
            "memory_usage_efficient": True,
            "api_quota_friendly": True,
            "single_request_per_analysis": True
        }
    }


if __name__ == "__main__":
    import uvicorn
    
    # Get all configuration from environment variables with dynamic defaults
    host = config.get_str("HOST", "0.0.0.0")
    port = config.get_int("PORT", 8000)
    reload = config.get_bool("RELOAD", False)
    
    # Check if API key is available
    api_key = config.get_str("GOOGLE_API_KEY")
    if not api_key:
        api_key_warning = config.get_str("API_KEY_WARNING", 
            "Warning: GOOGLE_API_KEY not found in environment variables!")
        api_key_instruction = config.get_str("API_KEY_INSTRUCTION", 
            "Please create a .env file with your Google API key.")
        print(f"❌ {api_key_warning}")
        print(api_key_instruction)
    else:
        api_key_success = config.get_str("API_KEY_SUCCESS", 
            "Google API key loaded successfully from .env file")
        print(f"✅ {api_key_success}")
    
    startup_server_msg = config.get_str("STARTUP_SERVER_MESSAGE", 
        "Starting server on {host}:{port} (reload: {reload})")
    print(f"🚀 {startup_server_msg.format(host=host, port=port, reload=reload)}")
    
    uvicorn.run(app, host=host, port=port, reload=reload)