
# Interview Tool

## 1. Application Vision

At the heart of our vision was creating an interactive experience powered by a Large Language Model (LLM) capable of conducting realistic job interview simulations.

Imagine preparing for an interview for a data science position, where the simulator conducts the interview in a manner similar to an actual HR representative.

The application uses information provided by the user to generate relevant interview questions, making the experience as authentic and personalized as possible.

However, not all interviews are identical, especially in the diverse field of data science, which includes numerous distinct positions.

To simulate the diversity of real-world interviews, the application must allow users to specify the exact position they are targeting.

We also considered the different interview methodologies used by companies, each with its own questions and approaches.

To address this, we decided that users should be able to select the company they aspire to work for, adding another layer of realism to the simulation.

---

## 2. Initial Application Requirements

The initial requirements for the application include:

- **Realistic Interview Simulations:** The application must be capable of conducting realistic job interview simulations.
- **Position Selection:** Users should be able to select the specific position they are targeting.
- **Company Selection:** Users should be able to select the company they aspire to work for.
- **Personalization:** Users should be able to provide information about their previous experience and skills to receive a more personalized interview.

Although these requirements establish a solid foundation for the application, they are not exhaustive.

---

## 3. Interview Assessment and Feedback

To effectively support interview preparation, it is important to assess users' performance and provide insightful feedback.

This feedback should:

- Highlight the user's strengths.
- Identify areas for improvement.
- Help users better prepare for real-world interviews.

To achieve this, our approach was to create a scoring system that evaluates a user's performance across various assessment criteria.

However, during our initial research, we recognized that adding a feedback feature alone might not differentiate our application from existing alternatives.

Several tools already offer interview simulations and feedback.

Therefore, we needed to introduce additional functionality that would help distinguish our application from competing solutions.

---

## 4. Understanding the Data Science Interview Process

To identify additional requirements, we revisited the structure of the data science interview process.

Data science interviews typically consist of one to four rounds, although the number of rounds varies depending on the company and position.

These interviews generally fall into two main categories:

- HR interviews
- Technical interviews

### HR Interviews

HR interviews are often a preliminary step in assessing a candidate's suitability for the company culture, team, and specific position.

These interviews typically focus less on technical expertise and more on understanding the candidate's:

- Work ethic
- Communication skills
- Overall suitability for the position and company

Depending on the company and interview structure, candidates may receive questions from categories such as:

- Behavioral questions
- Technical knowledge questions
- Situational questions
- Brainteasers
- Theoretical questions

### Technical Interviews

Technical interviews are designed to assess a candidate's technical knowledge and problem-solving abilities.

These interviews may evaluate coding skills through take-home assignments or tasks completed during the interview.

Common technical interview topics include:

- Technical expertise
- Case studies
- Coding skills
- Database skills

### Incorporating Both Interview Types

We decided to incorporate both HR and technical interviews into our application.

This approach allows users to rehearse different stages of the data science interview process rather than only simulating individual interview scenarios.

---

## 5. Interview Question Generation

An important consideration is how the Large Language Model generates relevant interview questions.

Our application will feature a comprehensive database containing real-world interview questions for both HR and technical interviews.

These questions will be organized according to the specific positions and companies that users select.

The model can use questions from this database as a reference when generating new interview questions.

This approach is intended to provide a more personalized and realistic interview experience.

---

## 6. Documenting Project Requirements

Documenting requirements early in the development process establishes a solid foundation for the project.

It ensures that team members, including developers and designers, understand the project's objectives and have a clear basis for exploring potential solutions.

Discussing these requirements with stakeholders also helps ensure that proposed milestones are realistic and achievable.

It is easy to become excited about a new application idea, which can lead to overestimating what can be accomplished within the given project constraints.

Establishing and discussing requirements early helps maintain realistic expectations throughout the development process.