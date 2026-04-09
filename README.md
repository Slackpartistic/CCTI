# CCTI
Curation of Organization-Specific Cyber Threat Intelligence  
Context-Specific CTI Curation  
Organizations get noisy and low-quality threat intelligence. This project builds a system to curate and personalize these feeds. It looks at a company's technology, industry, and risk profile to make better recommendations.  

How It Works  
Ingestion: The system gathers threat data using STIX and TAXII standards.  
Profiling: We create a digital profile of the company. This includes their software list (SBOM) and industry.  
Analysis: Python-based tools scan the data using text analysis and machine learning.  
Scoring: The engine calculates a risk score based on how well the threat matches the company profile.  
Output: Threats with a score above 0.6 are pushed to the security team. Lower scores are filtered out as noise.  

Technical Setup  
Platform: We use MISP as our main threat platform.  
Deployment: The system runs in a docker environment for consistency.  
Languages: We use Python for the curation logic and nlp components.  

Project Structure  
Docs/: Includes project scoping and team charter.  
Infrastructure/: Holds the misp installation guides and docker configs.  
Profiling/: Contains the organization profile schema and json instances.  
Analytics/: Home for NLP and machine learning source code.  

The Team  
Zexin Zhao: Team leader and machine learning.  
Maaz Arshad Beg: Technical lead and system integration.  
Aini Li: Text analysis specialist and scrum master.  
Jiarui Li: Organization profiling.  
Freshin Frances: Project support.  
