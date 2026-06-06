import streamlit as st
import re
import pandas as pd
from PyPDF2 import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# -------------------------
# PAGE CONFIG
# -------------------------

st.set_page_config(
    page_title="Campus2Career",
    page_icon="🚀",
    layout="wide"
)

# -------------------------
# HEADER
# -------------------------

st.title("🚀 Campus2Career")
st.markdown(
    "### Discover internships, jobs, hackathons and fellowships that match your profile."
)

# -------------------------
# LOAD DATASET
# -------------------------

try:
    opportunities = pd.read_csv("opportunities.csv")
except:
    st.error("opportunities.csv not found.")
    st.stop()

# -------------------------
# UPLOAD RESUME
# -------------------------

uploaded_file = st.file_uploader(
    "Upload Resume (PDF)",
    type=["pdf"]
)

if uploaded_file:

    # -------------------------
    # EXTRACT PDF TEXT
    # -------------------------

    reader = PdfReader(uploaded_file)

    resume_text = ""

    for page in reader.pages:
        text = page.extract_text()

        if text:
            resume_text += text

    st.success("✅ Resume uploaded successfully!")

    with st.expander("View Extracted Resume Text"):
        st.write(resume_text[:3000])

    # -------------------------
    # BUTTON
    # -------------------------

    if st.button("🚀 Analyze Resume"):

        # -------------------------
        # CAREER FIT ANALYSIS
        # -------------------------

        career_paths = {
            "Data Scientist":
                "python machine learning statistics pandas numpy sql",

            "ML Engineer":
                "python machine learning deep learning tensorflow pytorch",

            "Data Analyst":
                "sql excel power bi tableau statistics",

            "Backend Developer":
                "python java flask django api sql git",

            "Frontend Developer":
                "html css javascript react ui",

            "Cyber Security":
                "linux networking cyber security penetration testing",

            "Cloud Engineer":
                "aws docker kubernetes cloud linux",

            "DevOps Engineer":
                "docker kubernetes aws linux ci cd"
        }

        career_scores = {}

        for career, skills in career_paths.items():

            docs = [
                resume_text,
                skills
            ]

            vectorizer = TfidfVectorizer()

            vectors = vectorizer.fit_transform(docs)

            score = cosine_similarity(
                vectors[0:1],
                vectors[1:2]
            )[0][0]

            career_scores[career] = round(score * 100, 2)

        st.subheader("📈 Career Fit Analysis")

        career_df = pd.DataFrame(
            career_scores.items(),
            columns=["Career", "Fit Score"]
        )

        career_df = career_df.sort_values(
            by="Fit Score",
            ascending=False
        )

        st.bar_chart(
            career_df.set_index("Career")
        )

        st.dataframe(
            career_df,
            use_container_width=True
        )
                # -------------------------
        # SMART CAREER ADVISOR
        # -------------------------

        best_career = career_df.iloc[0]["Career"]
        best_score = career_df.iloc[0]["Fit Score"]

        st.subheader("🏆 Best Career Match")

        st.success(
            f"{best_career} ({best_score:.2f}% Match)"
        )

        if best_score >= 75:
            level = "Industry Ready"
        elif best_score >= 55:
            level = "Advanced"
        elif best_score >= 35:
            level = "Intermediate"
        else:
            level = "Beginner"

        st.info(
            f"Profile Level: {level}"
        )

        st.subheader("🎯 Career Insights")

        strengths = []

        if "python" in resume_text.lower():
            strengths.append("Python")

        if "sql" in resume_text.lower():
            strengths.append("SQL")

        if "machine learning" in resume_text.lower():
            strengths.append("Machine Learning")

        if "statistics" in resume_text.lower():
            strengths.append("Statistics")

        if "data analysis" in resume_text.lower():
            strengths.append("Data Analysis")

        if len(strengths) > 0:

            st.success(
                "Strong Areas: " +
                ", ".join(strengths)
            )

        st.subheader("🎤 Interview Readiness")

        interview_score = round(
        best_score,
        2
        )

        st.progress(
            interview_score / 100
        )

        st.write(
            f"Interview Readiness Score: {interview_score}%"
        )

        st.subheader("🚀 Recommended Next Action")

        if interview_score >= 80:

            st.success(
                "You are ready to start applying for internships/jobs immediately."
            )

        elif interview_score >= 60:

            st.warning(
                "Apply now, but improve missing skills to increase selection chances."
            )

        else:

            st.error(
                "Focus on building projects and learning missing skills before applying heavily."
            )

        # -------------------------
        # OPPORTUNITY MATCHING
        # -------------------------

        documents = [resume_text]

        for skill in opportunities["skills"]:
            documents.append(str(skill))

        vectorizer = TfidfVectorizer()

        vectors = vectorizer.fit_transform(documents)

        similarity_scores = cosine_similarity(
            vectors[0:1],
            vectors[1:]
        ).flatten()

        opportunities["match_score"] = similarity_scores * 100

        top_matches = opportunities.sort_values(
            by="match_score",
            ascending=False
        ).head(10)
        # -------------------------
# DASHBOARD METRICS
# -------------------------

        # -------------------------
        # DASHBOARD METRICS
        # -------------------------

        st.subheader("📊 Dashboard")

        col1, col2, col3 = st.columns(3)

        best_match_score = round(
            top_matches.iloc[0]["match_score"],
            2
        )

        col1.metric(
            "Best Match",
            f"{best_match_score}%"
        )

        col2.metric(
            "Total Opportunities",
            len(opportunities)
        )

        col3.metric(
            "Career Paths",
            len(career_paths)
        )

        # -------------------------
        # RESUME STRENGTH
        # -------------------------

        st.subheader("💪 Resume Strength Meter")

        resume_lower = resume_text.lower()

        skill_keywords = [
            "python",
            "java",
            "sql",
            "machine learning",
            "deep learning",
            "react",
            "docker",
            "aws",
            "git",
            "linux"
        ]

        skills_found = 0

        for skill in skill_keywords:
            if skill in resume_lower:
                skills_found += 1

        skills_score = min(skills_found, 10)

        projects_score = (
            8
            if "project" in resume_lower
            else 4
        )

        education_score = (
            9
            if "b.tech" in resume_lower
            or "btech" in resume_lower
            else 6
        )

        experience_score = (
            8
            if "intern" in resume_lower
            else 3
        )

        overall_score = (
            skills_score * 3
            + projects_score * 2
            + education_score * 2
            + experience_score * 3
        )

        overall_score = min(
            round(overall_score),
            100
        )

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "Skills",
            f"{skills_score}/10"
        )

        col2.metric(
            "Projects",
            f"{projects_score}/10"
        )

        col3.metric(
            "Education",
            f"{education_score}/10"
        )

        col4.metric(
            "Experience",
            f"{experience_score}/10"
        )

        st.progress(
            overall_score / 100
        )

        st.success(
            f"Overall Resume Score: {overall_score}/100"
        )

        # -------------------------
        # SKILL GAP ANALYSIS
        # -------------------------

        best_match = top_matches.iloc[0]

        required_skills = [
            skill.strip().lower()
            for skill in best_match["skills"].split(",")
        ]

        missing_skills = []

        for skill in required_skills:

            if skill not in resume_lower:
                missing_skills.append(skill)

        st.subheader("🎯 Skill Gap Analysis")

        st.write(
            f"Best Matching Opportunity: **{best_match['title']}**"
        )

        if missing_skills:

            st.warning(
                "Missing Skills: "
                + ", ".join(missing_skills)
            )

        else:

            st.success(
                "No major skill gaps detected!"
            )

        # -------------------------
        # LEARNING ROADMAP
        # -------------------------

        st.subheader("🗺️ Personalized Learning Roadmap")

        if missing_skills:

            for i, skill in enumerate(
                missing_skills[:4],
                start=1
            ):

                st.info(
                    f"Week {i}: Learn {skill.title()}"
                )

        else:

            st.success(
                "Your profile already aligns strongly with this opportunity."
            )

        # -------------------------
        # TOP OPPORTUNITIES
        # -------------------------

        st.subheader("🎯 Top Matching Opportunities")

        for _, row in top_matches.iterrows():

            st.markdown(
                f"""
### {row['title']}

**Type:** {row['type']}

**Location:** {row['location']}

**Stipend:** ₹{row['stipend']}

**Match Score:** {row['match_score']:.2f}%

---
"""
            )
# -------------------------
# FOOTER
# -------------------------

st.markdown("---")
st.caption("Built by Harsh Mukhi 🚀")