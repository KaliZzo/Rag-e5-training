"""
Document extractors for various file formats.
Supports PDF, HTML, XML (Wikipedia), and plain text.
"""

import json
import logging
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)


def extract_from_text(file_path: Path) -> Dict:
    """Extract text from plain text file."""
    try:
        text = file_path.read_text(encoding="utf-8")
        return {
            "text": text,
            "source": str(file_path),
            "format": "txt",
        }
    except Exception as e:
        logger.error(f"Error reading {file_path}: {e}")
        return None


def extract_from_xml_wikipedia(file_path: Path) -> List[Dict]:
    """Extract articles from Wikipedia XML dump."""
    logger.info(f"Parsing Wikipedia XML: {file_path}")
    documents = []
    
    try:
        # Parse XML with namespace handling
        tree = ET.parse(file_path)
        root = tree.getroot()
        
        # Get namespace from root (handle both 0.10 and 0.11)
        namespace = root.tag.split('}')[0].strip('{') if '}' in root.tag else None
        
        if namespace:
            ns = {"mw": namespace}
            pages = root.findall("mw:page", ns)
        else:
            # Fallback: no namespace
            ns = {}
            pages = root.findall("page")
        
        logger.info(f"Found {len(pages)} pages, processing...")
        
        for idx, page in enumerate(pages):
            if idx % 1000 == 0 and idx > 0:
                logger.info(f"  Processed {idx} pages, extracted {len(documents)} articles so far...")
            
            if namespace:
                title = page.find("mw:title", ns)
                text_elem = page.find(".//mw:text", ns)
            else:
                title = page.find("title")
                text_elem = page.find(".//text")
            
            if title is not None and text_elem is not None and text_elem.text:
                # Clean Wikipedia markup
                text = clean_wikipedia_markup(text_elem.text)
                
                if text and len(text.split()) > 50:  # Minimum 50 words
                    documents.append({
                        "text": text,
                        "source": str(file_path),
                        "format": "wiki_xml",
                        "metadata": {
                            "title": title.text,
                        }
                    })
        
        logger.info(f"Extracted {len(documents)} articles from Wikipedia XML")
        
    except Exception as e:
        logger.error(f"Error parsing Wikipedia XML {file_path}: {e}")
    
    return documents


def clean_wikipedia_markup(text: str) -> str:
    """Remove Wikipedia markup and formatting."""
    # Remove templates {{...}}
    text = re.sub(r'\{\{[^}]+\}\}', '', text)
    
    # Remove file references [[File:...]] or [[קובץ:...]]
    text = re.sub(r'\[\[(?:File|Image|קובץ|תמונה):[^\]]+\]\]', '', text, flags=re.IGNORECASE)
    
    # Remove category links [[Category:...]] or [[קטגוריה:...]]
    text = re.sub(r'\[\[(?:Category|קטגוריה):[^\]]+\]\]', '', text, flags=re.IGNORECASE)
    
    # Convert wikilinks [[text]] or [[link|text]] to plain text
    text = re.sub(r'\[\[(?:[^|\]]+\|)?([^\]]+)\]\]', r'\1', text)
    
    # Remove formatting markup
    text = re.sub(r"'{2,}", '', text)  # Remove bold/italic
    
    # Remove section headers == text ==
    text = re.sub(r'={2,}[^=]+={2,}', '', text)
    
    # Remove HTML comments
    text = re.sub(r'<!--.*?-->', '', text, flags=re.DOTALL)
    
    # Remove references <ref>...</ref>
    text = re.sub(r'<ref[^>]*>.*?</ref>', '', text, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r'<ref[^>]*/?>', '', text, flags=re.IGNORECASE)
    
    return text


def extract_from_html(file_path: Path) -> Dict:
    """Extract text from HTML file."""
    try:
        from bs4 import BeautifulSoup
        
        html = file_path.read_text(encoding="utf-8")
        soup = BeautifulSoup(html, "html.parser")
        
        # Remove script and style elements
        for element in soup(["script", "style", "meta", "link"]):
            element.decompose()
        
        text = soup.get_text(separator="\n")
        
        return {
            "text": text,
            "source": str(file_path),
            "format": "html",
        }
    except ImportError:
        logger.warning("BeautifulSoup not installed. Install with: pip install beautifulsoup4")
        return None
    except Exception as e:
        logger.error(f"Error parsing HTML {file_path}: {e}")
        return None


def extract_from_json(file_path: Path) -> List[Dict]:
    """Extract from JSONL or JSON file (e.g., OSCAR format)."""
    documents = []
    
    try:
        content = file_path.read_text(encoding="utf-8")
        
        # Try JSONL format (one JSON per line)
        if file_path.suffix == ".jsonl":
            for line in content.strip().split("\n"):
                if line:
                    obj = json.loads(line)
                    text = obj.get("text") or obj.get("content") or ""
                    if text:
                        documents.append({
                            "text": text,
                            "source": str(file_path),
                            "format": "jsonl",
                            "metadata": {k: v for k, v in obj.items() if k not in ["text", "content"]}
                        })
        else:
            # Regular JSON
            data = json.loads(content)
            if isinstance(data, list):
                for item in data:
                    if isinstance(item, dict):
                        text = item.get("text") or item.get("content") or ""
                        if text:
                            documents.append({
                                "text": text,
                                "source": str(file_path),
                                "format": "json",
                                "metadata": {k: v for k, v in item.items() if k not in ["text", "content"]}
                            })
            elif isinstance(data, dict):
                text = data.get("text") or data.get("content") or ""
                if text:
                    documents.append({
                        "text": text,
                        "source": str(file_path),
                        "format": "json",
                    })
        
        logger.info(f"Extracted {len(documents)} documents from {file_path}")
        
    except Exception as e:
        logger.error(f"Error parsing JSON {file_path}: {e}")
    
    return documents


def extract_documents(
    input_dir: Path,
    output_dir: Optional[Path] = None,
    formats: List[str] = None,
) -> List[Dict]:
    """
    Extract documents from various file formats.
    
    Args:
        input_dir: Directory containing raw documents
        output_dir: Directory to save extracted texts (optional)
        formats: List of formats to process (e.g., ["txt", "xml", "html", "json"])
    
    Returns:
        List of document dictionaries with 'text', 'source', 'format', 'metadata'
    """
    if formats is None:
        formats = ["txt", "xml", "html", "json", "jsonl"]
    
    input_dir = Path(input_dir)
    if not input_dir.exists():
        logger.warning(f"Input directory does not exist: {input_dir}")
        return []
    
    if output_dir:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
    
    all_documents = []
    
    # Process each file
    for file_path in input_dir.rglob("*"):
        if not file_path.is_file():
            continue
        
        suffix = file_path.suffix.lower().lstrip(".")
        
        if suffix not in formats:
            continue
        
        logger.info(f"Processing {file_path}")
        
        docs = None
        if suffix == "txt":
            doc = extract_from_text(file_path)
            docs = [doc] if doc else []
        elif suffix == "xml":
            docs = extract_from_xml_wikipedia(file_path)
        elif suffix in ["html", "htm"]:
            doc = extract_from_html(file_path)
            docs = [doc] if doc else []
        elif suffix in ["json", "jsonl"]:
            docs = extract_from_json(file_path)
        
        if docs:
            all_documents.extend(docs)
            
            # Optionally save extracted text
            if output_dir:
                for i, doc in enumerate(docs):
                    out_name = f"{file_path.stem}_{i}.txt" if len(docs) > 1 else f"{file_path.stem}.txt"
                    out_path = output_dir / out_name
                    out_path.write_text(doc["text"], encoding="utf-8")
    
    logger.info(f"Extracted {len(all_documents)} total documents")
    return all_documents

