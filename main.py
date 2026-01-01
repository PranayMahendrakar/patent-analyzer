"""
Patent Analysis Tool
AI-powered patent review and similarity detection
Author: Pranay M
"""

import ollama
import json
import hashlib
from datetime import datetime
from pathlib import Path
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.prompt import Prompt, Confirm
from rich.progress import Progress, SpinnerColumn, TextColumn
import sys
import re

console = Console()
MODEL = "llama3.2"
DATA_DIR = Path("patent_data")
DATA_DIR.mkdir(exist_ok=True)


# ============= Patent Database =============

class PatentDatabase:
    """Store and search patents"""
    
    def __init__(self):
        self.db_file = DATA_DIR / "patents.json"
        self.patents = self._load()
    
    def _load(self) -> dict:
        if self.db_file.exists():
            return json.loads(self.db_file.read_text())
        return {}
    
    def _save(self):
        self.db_file.write_text(json.dumps(self.patents, indent=2))
    
    def add_patent(self, patent_id: str, data: dict) -> bool:
        """Add patent to database"""
        self.patents[patent_id] = {
            **data,
            "added": datetime.now().isoformat(),
            "id": patent_id
        }
        self._save()
        return True
    
    def get_patent(self, patent_id: str) -> dict:
        """Get patent by ID"""
        return self.patents.get(patent_id)
    
    def search(self, query: str, field: str = "all") -> list:
        """Search patents"""
        results = []
        query_lower = query.lower()
        
        for patent_id, patent in self.patents.items():
            if field == "all":
                searchable = json.dumps(patent).lower()
            else:
                searchable = str(patent.get(field, "")).lower()
            
            if query_lower in searchable:
                results.append(patent)
        
        return results
    
    def get_all(self) -> list:
        """Get all patents"""
        return list(self.patents.values())


# ============= Patent Analyzers =============

class PatentParser:
    """Parse patent applications"""
    
    def parse(self, text: str) -> dict:
        """Extract structured data from patent text"""
        prompt = f"""Parse this patent application and extract structured information:

PATENT TEXT:
{text[:4000]}

Extract:
1. Title
2. Abstract/Summary
3. Technical Field
4. Background/Prior Art mentioned
5. Key Claims (list the main claims)
6. Drawings/Figures mentioned
7. Key Technical Terms
8. Inventors (if mentioned)
9. Filing Date (if mentioned)

Format as JSON with these keys: title, abstract, field, background, claims, figures, terms, inventors, filing_date
For missing info, use null."""

        response = ollama.generate(model=MODEL, prompt=prompt)
        
        try:
            text_resp = response['response']
            start = text_resp.find('{')
            end = text_resp.rfind('}') + 1
            if start != -1 and end > start:
                return json.loads(text_resp[start:end])
        except:
            pass
        
        return {"raw": response['response'], "original_text": text[:2000]}


class SimilarityAnalyzer:
    """Analyze patent similarity"""
    
    def __init__(self, db: PatentDatabase):
        self.db = db
    
    def find_similar(self, patent_data: dict, threshold: float = 0.5) -> list:
        """Find similar patents in database"""
        existing_patents = self.db.get_all()
        
        if not existing_patents:
            return []
        
        prompt = f"""Compare this new patent application to existing patents and identify similarities:

NEW PATENT:
Title: {patent_data.get('title', 'Unknown')}
Abstract: {patent_data.get('abstract', 'Not provided')}
Claims: {json.dumps(patent_data.get('claims', [])[:5])}
Field: {patent_data.get('field', 'Unknown')}

EXISTING PATENTS:
{json.dumps([{
    'id': p.get('id'),
    'title': p.get('title'),
    'abstract': p.get('abstract', '')[:200],
    'field': p.get('field'),
    'claims': p.get('claims', [])[:3]
} for p in existing_patents[:10]], indent=2)}

For each existing patent, provide:
1. similarity_score (0.0 to 1.0)
2. overlapping_elements (list of similar aspects)
3. potential_conflict (true/false)
4. analysis (brief explanation)

Format as JSON array."""

        response = ollama.generate(model=MODEL, prompt=prompt)
        
        try:
            text_resp = response['response']
            start = text_resp.find('[')
            end = text_resp.rfind(']') + 1
            if start != -1 and end > start:
                results = json.loads(text_resp[start:end])
                return [r for r in results if r.get('similarity_score', 0) >= threshold]
        except:
            pass
        
        return [{"raw_analysis": response['response']}]
    
    def detailed_comparison(self, patent1: dict, patent2: dict) -> str:
        """Detailed comparison of two patents"""
        prompt = f"""Perform a detailed comparison of these two patents:

PATENT 1:
{json.dumps(patent1, indent=2, default=str)[:2000]}

PATENT 2:
{json.dumps(patent2, indent=2, default=str)[:2000]}

Analyze:
1. **Claim Overlap**: Which claims are similar or identical?
2. **Technical Approach**: How do the technical solutions differ?
3. **Prior Art**: Could one be considered prior art for the other?
4. **Novelty Issues**: What novelty concerns exist?
5. **Scope Overlap**: Do the patent scopes overlap?
6. **Potential Infringement**: Risk assessment

Provide a thorough legal-style comparison."""

        response = ollama.generate(model=MODEL, prompt=prompt)
        return response['response']


class ClaimAnalyzer:
    """Analyze patent claims"""
    
    def analyze_claims(self, claims: list) -> dict:
        """Analyze patent claims for strength and validity"""
        prompt = f"""Analyze these patent claims:

CLAIMS:
{json.dumps(claims, indent=2)}

Evaluate:
1. **Claim Types**: Independent vs dependent claims
2. **Claim Scope**: Breadth of each claim
3. **Claim Strength**: Likelihood of being granted
4. **Potential Weaknesses**: Anticipation, obviousness concerns
5. **Suggested Improvements**: How to strengthen claims
6. **Key Limitations**: Important claim limitations

Format as JSON with: claim_analysis (array), overall_strength (1-10), recommendations (array)"""

        response = ollama.generate(model=MODEL, prompt=prompt)
        
        try:
            text_resp = response['response']
            start = text_resp.find('{')
            end = text_resp.rfind('}') + 1
            if start != -1 and end > start:
                return json.loads(text_resp[start:end])
        except:
            pass
        
        return {"raw_analysis": response['response']}


class PriorArtSearcher:
    """Search for prior art"""
    
    def search(self, patent_data: dict) -> str:
        """Suggest prior art search strategy"""
        prompt = f"""Based on this patent application, suggest a prior art search strategy:

PATENT:
Title: {patent_data.get('title', 'Unknown')}
Abstract: {patent_data.get('abstract', 'Not provided')}
Field: {patent_data.get('field', 'Unknown')}
Key Terms: {patent_data.get('terms', [])}

Provide:
1. **Keywords & Synonyms**: Search terms to use
2. **Classification Codes**: Suggested IPC/CPC classes
3. **Search Databases**: Where to search (USPTO, EPO, WIPO, etc.)
4. **Search Strategy**: Boolean search strings
5. **Time Period**: Relevant timeframe to search
6. **Key Inventors/Companies**: Who to look for
7. **Adjacent Fields**: Related areas to check

Be specific and practical."""

        response = ollama.generate(model=MODEL, prompt=prompt)
        return response['response']


class PatentabilityCriteria:
    """Evaluate patentability"""
    
    def evaluate(self, patent_data: dict) -> dict:
        """Evaluate patent against key criteria"""
        prompt = f"""Evaluate this patent application against patentability criteria:

PATENT:
{json.dumps(patent_data, indent=2, default=str)[:3000]}

Evaluate against:

1. **Novelty**: Is the invention new? (Score 1-10)
2. **Non-Obviousness**: Would it be obvious to a skilled person? (Score 1-10)
3. **Utility**: Is it useful? (Score 1-10)
4. **Enablement**: Is it described sufficiently? (Score 1-10)
5. **Written Description**: Does it adequately describe the invention? (Score 1-10)
6. **Subject Matter**: Is it patentable subject matter? (Yes/No)

For each criterion, provide:
- Score or assessment
- Analysis
- Concerns
- Recommendations

Format as JSON."""

        response = ollama.generate(model=MODEL, prompt=prompt)
        
        try:
            text_resp = response['response']
            start = text_resp.find('{')
            end = text_resp.rfind('}') + 1
            if start != -1 and end > start:
                return json.loads(text_resp[start:end])
        except:
            pass
        
        return {"raw_evaluation": response['response']}


class InfringementChecker:
    """Check for potential infringement"""
    
    def check(self, product_description: str, patent_claims: list) -> str:
        """Check if a product might infringe on patent claims"""
        prompt = f"""Analyze potential patent infringement:

PRODUCT/TECHNOLOGY DESCRIPTION:
{product_description}

PATENT CLAIMS:
{json.dumps(patent_claims, indent=2)}

Analyze:
1. **Literal Infringement**: Does the product literally infringe each claim element?
2. **Doctrine of Equivalents**: Could it infringe under equivalents?
3. **Claim-by-Claim Analysis**: Which specific claims might be infringed?
4. **Design-Around Options**: How could one avoid infringement?
5. **Risk Assessment**: Overall infringement risk (Low/Medium/High)

Provide detailed legal-style analysis.

DISCLAIMER: This is an AI analysis and should not replace professional legal advice."""

        response = ollama.generate(model=MODEL, prompt=prompt)
        return response['response']


# ============= Report Generator =============

class PatentReport:
    """Generate comprehensive patent reports"""
    
    def generate(self, patent_data: dict, analyses: dict) -> str:
        """Generate full patent analysis report"""
        prompt = f"""Generate a comprehensive patent analysis report:

PATENT DATA:
{json.dumps(patent_data, indent=2, default=str)[:2000]}

ANALYSES:
{json.dumps(analyses, indent=2, default=str)[:2000]}

Create a professional report with:
1. Executive Summary
2. Patent Overview
3. Claim Analysis
4. Patentability Assessment
5. Similarity/Prior Art Findings
6. Strengths and Weaknesses
7. Recommendations
8. Conclusion

Format as a professional legal/technical document."""

        response = ollama.generate(model=MODEL, prompt=prompt)
        return response['response']


# ============= CLI Interface =============

def show_banner():
    """Display application banner"""
    banner = """
╔══════════════════════════════════════════════════════════════╗
║              📜 Patent Analysis Tool 📜                       ║
║           AI-Powered Patent Review & Analysis                 ║
║                   Author: Pranay M                            ║
╚══════════════════════════════════════════════════════════════╝
    """
    console.print(Panel(banner, style="bold blue"))


def show_menu():
    """Display main menu"""
    table = Table(title="Patent Tools", show_header=False, box=None)
    table.add_column("Option", style="cyan")
    table.add_column("Description")
    
    table.add_row("1", "📄 Parse Patent Application")
    table.add_row("2", "🔍 Find Similar Patents")
    table.add_row("3", "⚖️  Analyze Claims")
    table.add_row("4", "📚 Prior Art Search Strategy")
    table.add_row("5", "✅ Patentability Evaluation")
    table.add_row("6", "⚠️  Infringement Check")
    table.add_row("7", "📊 Generate Full Report")
    table.add_row("8", "➕ Add Patent to Database")
    table.add_row("9", "🗃️  View Database")
    table.add_row("0", "🚪 Exit")
    
    console.print(table)


def get_text_input() -> str:
    """Get multiline text input"""
    console.print("\n[cyan]Enter patent text (paste and press Enter twice to finish):[/cyan]")
    lines = []
    empty_count = 0
    
    while True:
        try:
            line = input()
            if line == "":
                empty_count += 1
                if empty_count >= 2:
                    break
            else:
                empty_count = 0
            lines.append(line)
        except EOFError:
            break
    
    return "\n".join(lines).strip()


def parse_patent():
    """Parse a patent application"""
    text = get_text_input()
    if not text:
        console.print("[red]No text provided[/red]")
        return None
    
    parser = PatentParser()
    
    with Progress(SpinnerColumn(), TextColumn("Parsing patent...")) as progress:
        task = progress.add_task("", total=None)
        result = parser.parse(text)
    
    console.print(Panel(json.dumps(result, indent=2, default=str), title="Parsed Patent"))
    
    if Confirm.ask("Save to database?"):
        db = PatentDatabase()
        patent_id = Prompt.ask("Patent ID/Number")
        db.add_patent(patent_id, result)
        console.print(f"[green]Saved as {patent_id}[/green]")
    
    return result


def find_similar():
    """Find similar patents"""
    db = PatentDatabase()
    
    if not db.get_all():
        console.print("[yellow]No patents in database. Add some first.[/yellow]")
        return
    
    console.print("\n[cyan]Enter new patent details:[/cyan]")
    title = Prompt.ask("Title")
    abstract = Prompt.ask("Abstract")
    field = Prompt.ask("Technical Field")
    claims = Prompt.ask("Key Claims (comma-separated)")
    
    patent_data = {
        "title": title,
        "abstract": abstract,
        "field": field,
        "claims": [c.strip() for c in claims.split(",")]
    }
    
    analyzer = SimilarityAnalyzer(db)
    
    with Progress(SpinnerColumn(), TextColumn("Finding similar patents...")) as progress:
        task = progress.add_task("", total=None)
        results = analyzer.find_similar(patent_data)
    
    if results:
        console.print(Panel(json.dumps(results, indent=2, default=str), title="Similar Patents"))
    else:
        console.print("[green]No similar patents found above threshold.[/green]")


def analyze_claims():
    """Analyze patent claims"""
    console.print("\n[cyan]Enter claims (one per line, empty line to finish):[/cyan]")
    claims = []
    while True:
        claim = input()
        if not claim:
            break
        claims.append(claim)
    
    if not claims:
        console.print("[red]No claims provided[/red]")
        return
    
    analyzer = ClaimAnalyzer()
    
    with Progress(SpinnerColumn(), TextColumn("Analyzing claims...")) as progress:
        task = progress.add_task("", total=None)
        result = analyzer.analyze_claims(claims)
    
    if 'raw_analysis' in result:
        console.print(Panel(result['raw_analysis'], title="Claim Analysis"))
    else:
        console.print(Panel(json.dumps(result, indent=2, default=str), title="Claim Analysis"))


def prior_art_search():
    """Get prior art search strategy"""
    title = Prompt.ask("Patent Title")
    abstract = Prompt.ask("Abstract")
    field = Prompt.ask("Technical Field")
    terms = Prompt.ask("Key Terms (comma-separated)")
    
    patent_data = {
        "title": title,
        "abstract": abstract,
        "field": field,
        "terms": [t.strip() for t in terms.split(",")]
    }
    
    searcher = PriorArtSearcher()
    
    with Progress(SpinnerColumn(), TextColumn("Generating search strategy...")) as progress:
        task = progress.add_task("", total=None)
        strategy = searcher.search(patent_data)
    
    console.print(Panel(strategy, title="Prior Art Search Strategy"))


def patentability_eval():
    """Evaluate patentability"""
    parsed = parse_patent()
    if not parsed:
        return
    
    evaluator = PatentabilityCriteria()
    
    with Progress(SpinnerColumn(), TextColumn("Evaluating patentability...")) as progress:
        task = progress.add_task("", total=None)
        result = evaluator.evaluate(parsed)
    
    if 'raw_evaluation' in result:
        console.print(Panel(result['raw_evaluation'], title="Patentability Evaluation"))
    else:
        console.print(Panel(json.dumps(result, indent=2, default=str), title="Patentability Evaluation"))


def infringement_check():
    """Check for infringement"""
    console.print("\n[cyan]Enter product/technology description:[/cyan]")
    product = get_text_input()
    
    console.print("\n[cyan]Enter patent claims to check against (one per line):[/cyan]")
    claims = []
    while True:
        claim = input()
        if not claim:
            break
        claims.append(claim)
    
    if not product or not claims:
        console.print("[red]Both product description and claims are required[/red]")
        return
    
    checker = InfringementChecker()
    
    with Progress(SpinnerColumn(), TextColumn("Analyzing infringement risk...")) as progress:
        task = progress.add_task("", total=None)
        result = checker.check(product, claims)
    
    console.print(Panel(result, title="Infringement Analysis"))
    console.print("[dim]DISCLAIMER: This is AI analysis, not legal advice.[/dim]")


def generate_report():
    """Generate comprehensive report"""
    db = PatentDatabase()
    
    patent_id = Prompt.ask("Patent ID to analyze")
    patent = db.get_patent(patent_id)
    
    if not patent:
        console.print("[red]Patent not found. Parse one first.[/red]")
        return
    
    analyses = {}
    
    with Progress(SpinnerColumn(), TextColumn("Running analyses...")) as progress:
        task = progress.add_task("", total=None)
        
        # Claim analysis
        if patent.get('claims'):
            claim_analyzer = ClaimAnalyzer()
            analyses['claims'] = claim_analyzer.analyze_claims(patent['claims'])
        
        # Patentability
        evaluator = PatentabilityCriteria()
        analyses['patentability'] = evaluator.evaluate(patent)
        
        # Prior art strategy
        searcher = PriorArtSearcher()
        analyses['prior_art'] = searcher.search(patent)
        
        # Generate report
        reporter = PatentReport()
        progress.update(task, description="Generating report...")
        report = reporter.generate(patent, analyses)
    
    console.print(Panel(report, title=f"Patent Report: {patent_id}"))
    
    if Confirm.ask("Save report to file?"):
        filename = f"patent_report_{patent_id}_{datetime.now().strftime('%Y%m%d')}.txt"
        Path(filename).write_text(report)
        console.print(f"[green]Saved to {filename}[/green]")


def add_to_database():
    """Add patent to database"""
    db = PatentDatabase()
    
    patent_id = Prompt.ask("Patent ID/Number")
    title = Prompt.ask("Title")
    abstract = Prompt.ask("Abstract")
    field = Prompt.ask("Technical Field")
    claims_input = Prompt.ask("Key Claims (comma-separated)")
    
    patent_data = {
        "title": title,
        "abstract": abstract,
        "field": field,
        "claims": [c.strip() for c in claims_input.split(",") if c.strip()]
    }
    
    db.add_patent(patent_id, patent_data)
    console.print(f"[green]Patent {patent_id} added to database[/green]")


def view_database():
    """View patent database"""
    db = PatentDatabase()
    patents = db.get_all()
    
    if not patents:
        console.print("[yellow]Database is empty[/yellow]")
        return
    
    table = Table(title=f"Patent Database ({len(patents)} patents)")
    table.add_column("ID", style="cyan")
    table.add_column("Title")
    table.add_column("Field")
    table.add_column("Claims")
    
    for p in patents:
        table.add_row(
            p.get('id', 'N/A'),
            p.get('title', 'Unknown')[:40],
            p.get('field', 'N/A')[:20],
            str(len(p.get('claims', [])))
        )
    
    console.print(table)


def main():
    """Main entry point"""
    show_banner()
    
    try:
        ollama.list()
    except Exception:
        console.print("[red]Error: Ollama not running. Start with: ollama serve[/red]")
        sys.exit(1)
    
    while True:
        show_menu()
        choice = Prompt.ask("\nSelect option", default="0")
        
        if choice == "0":
            console.print("[yellow]Goodbye![/yellow]")
            break
        elif choice == "1":
            parse_patent()
        elif choice == "2":
            find_similar()
        elif choice == "3":
            analyze_claims()
        elif choice == "4":
            prior_art_search()
        elif choice == "5":
            patentability_eval()
        elif choice == "6":
            infringement_check()
        elif choice == "7":
            generate_report()
        elif choice == "8":
            add_to_database()
        elif choice == "9":
            view_database()
        else:
            console.print("[red]Invalid option[/red]")
        
        console.print("\n" + "="*60 + "\n")


if __name__ == "__main__":
    main()
