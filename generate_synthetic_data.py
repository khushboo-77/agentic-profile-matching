"""
Generates 100 synthetic resumes (plain text) into data/resumes/.

This is deterministic, template-based generation (no LLM calls needed) so the
candidate pool is free, fast to regenerate, and reproducible. The pool is
intentionally varied across roles, skill sets, and seniority so the agent's
filtering, ranking and explainability logic has real signal to work with -
including a clear set of strong matches for the sample JD (React + Node/Python,
3+ years) and a clear set of poor matches (other stacks, junior, etc).
"""

import random
import os

random.seed(42)

OUT_DIR = os.path.join(os.path.dirname(__file__), "data", "resumes")
os.makedirs(OUT_DIR, exist_ok=True)

FIRST_NAMES = [
    "Aarav", "Priya", "Rohan", "Ananya", "Vikram", "Sneha", "Karan", "Isha",
    "Arjun", "Divya", "Rahul", "Neha", "Aditya", "Pooja", "Sahil", "Kavya",
    "Manish", "Riya", "Siddharth", "Tanvi", "Nikhil", "Meera", "Varun", "Shreya",
    "Akash", "Simran", "Devansh", "Anjali", "Gaurav", "Ritika", "Yash", "Nisha",
    "Harsh", "Pallavi", "Aman", "Swati", "Raj", "Lakshmi", "Vivek", "Trisha",
    "John", "Jane", "Michael", "Emily", "David", "Sarah", "Daniel", "Laura",
    "James", "Olivia",
]
LAST_NAMES = [
    "Sharma", "Verma", "Iyer", "Reddy", "Nair", "Gupta", "Mehta", "Kapoor",
    "Joshi", "Singh", "Patel", "Rao", "Bose", "Chatterjee", "Pillai", "Menon",
    "Agarwal", "Khanna", "Malhotra", "Bhatt", "Smith", "Johnson", "Brown",
    "Williams", "Taylor", "Anderson", "Thomas", "Moore", "Clark", "Lewis",
]

ROLE_PROFILES = {
    "fullstack_react_node": {
        "title": "Full Stack Engineer",
        "core": ["React", "Node.js", "JavaScript", "REST APIs", "Git"],
        "pool": ["TypeScript", "Redux", "PostgreSQL", "MySQL", "Express.js",
                 "AWS", "Docker", "GraphQL", "Jest", "Cypress", "Kubernetes",
                 "CI/CD", "MongoDB", "Next.js", "Tailwind CSS"],
        "weight": 28,
    },
    "fullstack_react_python": {
        "title": "Full Stack Engineer",
        "core": ["React", "Python", "Django", "REST APIs", "Git"],
        "pool": ["TypeScript", "PostgreSQL", "Flask", "AWS", "Docker",
                 "GraphQL", "PyTest", "Redis", "Celery", "CI/CD", "MySQL"],
        "weight": 14,
    },
    "frontend_only": {
        "title": "Frontend Engineer",
        "core": ["React", "JavaScript", "HTML", "CSS", "Git"],
        "pool": ["TypeScript", "Redux", "Vue.js", "Next.js", "Jest",
                 "Cypress", "Tailwind CSS", "Webpack", "Figma"],
        "weight": 14,
    },
    "backend_java": {
        "title": "Backend Engineer",
        "core": ["Java", "Spring Boot", "REST APIs", "SQL", "Git"],
        "pool": ["PostgreSQL", "MySQL", "Kafka", "Docker", "Kubernetes",
                 "AWS", "Microservices", "Hibernate", "Jenkins", "JUnit"],
        "weight": 16,
    },
    "backend_python": {
        "title": "Backend Engineer",
        "core": ["Python", "Django", "REST APIs", "SQL", "Git"],
        "pool": ["Flask", "FastAPI", "PostgreSQL", "Docker", "AWS", "Celery",
                 "Redis", "PyTest", "Kubernetes", "GraphQL"],
        "weight": 12,
    },
    "devops": {
        "title": "DevOps Engineer",
        "core": ["AWS", "Docker", "Kubernetes", "CI/CD", "Terraform"],
        "pool": ["Jenkins", "Ansible", "Python", "Bash", "Prometheus",
                 "Grafana", "Linux", "GCP", "Azure"],
        "weight": 6,
    },
    "data_engineer": {
        "title": "Data Engineer",
        "core": ["Python", "SQL", "ETL", "Apache Spark", "Airflow"],
        "pool": ["AWS", "Redshift", "Kafka", "Snowflake", "PostgreSQL",
                 "Docker", "Pandas"],
        "weight": 5,
    },
    "mobile": {
        "title": "Mobile Engineer",
        "core": ["React Native", "JavaScript", "iOS", "Android", "Git"],
        "pool": ["TypeScript", "Swift", "Kotlin", "Firebase", "REST APIs",
                 "Redux"],
        "weight": 5,
    },
}

COMPANIES = [
    "TechNova Solutions", "Bluepeak Systems", "CloudCart Inc", "Orbit Labs",
    "Vertex Software", "Quantum Byte", "Northwind Digital", "Stratus Works",
    "Pinnacle Softech", "Helix Innovations", "Skyline Apps", "Riverbed Tech",
    "Coral Systems", "Lumen Software", "ZenithSoft", "Apex Digital Co",
    "Meridian Tech", "Crestline Labs", "Ironwood Systems", "BrightPath IT",
]

EDUCATION = [
    "B.Tech in Computer Science, IIT Bombay",
    "B.E. in Information Technology, BITS Pilani",
    "B.Tech in Computer Science, NIT Trichy",
    "B.Sc in Computer Science, Delhi University",
    "M.Tech in Computer Science, IIIT Hyderabad",
    "B.Tech in Electronics & Computer Engineering, VIT Vellore",
    "B.E. in Computer Engineering, Pune University",
    "B.Tech in CSE, IIT Delhi",
    "MCA, Anna University",
    "B.Sc in Software Engineering, Manipal Institute of Technology",
]

SUMMARY_TEMPLATES = [
    "{title} with {years} years of experience building {domain} applications. "
    "Passionate about clean code, performance, and mentoring junior engineers.",
    "Results-driven {title} with {years} years of professional experience "
    "delivering scalable {domain} systems for high-growth product teams.",
    "{title} with {years} years building and shipping production software. "
    "Strong believer in test-driven development and pragmatic architecture.",
    "Experienced {title} ({years} years) specializing in {domain}, with a "
    "track record of leading features from design through to production.",
]

DOMAINS = ["e-commerce", "fintech", "SaaS", "healthtech", "logistics",
           "edtech", "consumer social", "B2B platform", "marketplace"]


def pick_role():
    roles = list(ROLE_PROFILES.keys())
    weights = [ROLE_PROFILES[r]["weight"] for r in roles]
    return random.choices(roles, weights=weights, k=1)[0]


def gen_resume(idx: int):
    role_key = pick_role()
    profile = ROLE_PROFILES[role_key]
    name = f"{random.choice(FIRST_NAMES)} {random.choice(LAST_NAMES)}"
    years = random.choices(
        [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12],
        weights=[4, 6, 8, 12, 12, 10, 9, 8, 7, 6, 5, 3],
        k=1,
    )[0]

    core_skills = list(profile["core"])
    extra_count = random.randint(3, 7)
    extra_skills = random.sample(profile["pool"], min(extra_count, len(profile["pool"])))
    all_skills = core_skills + extra_skills
    random.shuffle(all_skills)

    num_jobs = 1 if years <= 1 else min(4, max(1, years // 2))
    jobs = []
    remaining_years = years
    for j in range(num_jobs):
        if j == num_jobs - 1:
            stint = remaining_years
        else:
            stint = max(1, round(remaining_years / (num_jobs - j) * random.uniform(0.6, 1.3)))
            stint = min(stint, remaining_years)
        remaining_years -= stint
        jobs.append({
            "company": random.choice(COMPANIES),
            "title": profile["title"] if j == num_jobs - 1 else
                     ("Junior " + profile["title"] if years < 3 else profile["title"]),
            "years": max(stint, 0.5 if years == 0 else 1),
        })

    domain = random.choice(DOMAINS)
    summary = random.choice(SUMMARY_TEMPLATES).format(
        title=profile["title"], years=years, domain=domain
    )

    candidate_id = f"CAND-{idx:03d}"
    lines = []
    lines.append(f"Candidate ID: {candidate_id}")
    lines.append(f"Name: {name}")
    lines.append(f"Target Role: {profile['title']}")
    lines.append(f"Total Experience: {years} years")
    lines.append(f"Email: {name.lower().replace(' ', '.')}{idx}@example.com")
    lines.append("")
    lines.append("SUMMARY")
    lines.append(summary)
    lines.append("")
    lines.append("SKILLS")
    lines.append(", ".join(all_skills))
    lines.append("")
    lines.append("EXPERIENCE")
    for job in jobs:
        lines.append(f"- {job['title']} at {job['company']} ({job['years']:.1f} years)")
        bullet_skill_sample = random.sample(all_skills, min(3, len(all_skills)))
        lines.append(
            f"  Built and maintained features using {', '.join(bullet_skill_sample)}; "
            f"collaborated with cross-functional teams in an agile environment."
        )
    lines.append("")
    lines.append("EDUCATION")
    lines.append(random.choice(EDUCATION))
    lines.append("")
    lines.append("CERTIFICATIONS")
    if random.random() < 0.3:
        lines.append(random.choice([
            "AWS Certified Solutions Architect – Associate",
            "Certified Kubernetes Administrator (CKA)",
            "Meta Front-End Developer Professional Certificate",
            "Oracle Certified Professional, Java SE",
        ]))
    else:
        lines.append("None")

    return candidate_id, "\n".join(lines)


def main():
    manifest = []
    for i in range(1, 101):
        cid, text = gen_resume(i)
        path = os.path.join(OUT_DIR, f"{cid}.txt")
        with open(path, "w") as f:
            f.write(text)
        manifest.append(cid)
    print(f"Generated {len(manifest)} resumes into {OUT_DIR}")


if __name__ == "__main__":
    main()
