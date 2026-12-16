
# Activity Diagrams

## 1. Introduction

We have established the foundation for our LLM-powered application and introduced its database structure.

The next step is to create a clear architectural plan.

Just as an architect creates a blueprint for a building, we must carefully plan the architecture of our application.

In software development, system architecture refers to the high-level structure of a system, outlining how different components interact to satisfy technical and business requirements.

In our application, these components include:

- The Large Language Model (LLM).
- The database.
- The user interface.

To visualize the application's workflow, we can use a tool known as an activity diagram.

Activity diagrams help us map the flow of processes within a system, illustrating how different activities and decisions interact throughout a workflow.

By using activity diagrams, we can better understand how the system operates and identify areas that may require improvement.

---

## 2. Components of an Activity Diagram

Activity diagrams consist of several components that represent different stages, actions, decisions, and transitions within a workflow.

### Start Point

The start point, also known as the initial node, represents the beginning of a process.

It is represented by a filled circle.

In the context of our application, the start point represents the moment when the user begins interacting with the system.

### Activity

Activities represent individual actions or steps performed within a workflow.

They are represented by rounded rectangles.

Examples of activities within our interview simulator include:

- Entering personal information.
- Selecting a position.
- Selecting a company.
- Answering interview questions.
- Reviewing interview feedback.

### Decision Node

A decision node represents a point in the workflow where the process branches based on specific conditions.

Decision nodes are represented by diamond shapes.

For example, during an interview, the system may determine which question to ask next based on the candidate's previous responses.

The selected condition determines which path the workflow follows.

### Merge Node

A merge node combines alternative paths created by a decision node.

Like a decision node, a merge node is represented by a diamond shape.

However, unlike a decision node, a merge node does not introduce new branches.

Instead, it brings alternative flows back into a single path, allowing the process to continue along a unified workflow.

### Control Flow

Arrows represent the flow from one step to another within an activity diagram.

They indicate the direction of the workflow and connect activities, decision nodes, and other diagram components.

### Fork Node

A fork node divides a workflow into multiple parallel paths.

It is represented by a horizontal or vertical bar with multiple outgoing arrows.

These outgoing paths represent activities that can proceed concurrently.

### Join Node

A join node combines two or more parallel flows into a single flow.

Like a fork node, a join node is represented by a horizontal or vertical bar.

A join node typically synchronizes parallel activities that began with a fork, allowing the workflow to continue once the required incoming activities have been completed.

Fork and join nodes will not appear in the activity diagram for our interview simulator, but they are important components of activity diagrams.

### End Point

The end point, also known as the activity final node, represents the conclusion of the process.

It is represented by a filled circle surrounded by an outer circle.

The end point indicates that the activity has been completed.

### Activity Diagram Component Summary

| Component | Representation | Purpose |
| --- | --- | --- |
| Start Point | Filled circle | Indicates the beginning of a process. |
| Activity | Rounded rectangle | Represents an action or step. |
| Decision Node | Diamond | Introduces alternative paths based on conditions. |
| Merge Node | Diamond | Combines alternative paths into a single flow. |
| Control Flow | Arrow | Indicates the direction of the workflow. |
| Fork Node | Horizontal or vertical bar | Divides a workflow into parallel paths. |
| Join Node | Horizontal or vertical bar | Synchronizes parallel paths. |
| End Point | Filled circle surrounded by an outer circle | Indicates the conclusion of a process. |

---

## 3. Reviewing the Application Requirements

Before constructing the activity diagram for our interview simulator, we must revisit the requirements established during the planning stage.

These requirements will serve as a checklist to ensure that every essential element is incorporated into the application's workflow.

### Personalizing an Interview

Users should be able to personalize their interview experience by:

- Providing information about their previous experience.
- Providing information about their relevant skills.

### Customizing an Interview

Users should be able to customize their interview by:

- Choosing a specific position.
- Choosing a specific company.

### Evaluating the Interview

The application should evaluate the user's interview performance by:

- Providing feedback.
- Presenting a score based on various evaluation criteria.

---

## 4. Designing the Activity Diagram

### Start Point

The start point represents the initiation of the process, when the user begins interacting with the application.

It is important to distinguish between the beginning of the application workflow and the beginning of the actual interview.

The interview itself begins later in the workflow, after the user has completed the necessary setup activities.

### Selecting an Interview Type

In the full version of the application, the first activity would involve selecting between two interview types:

- HR interview.
- Technical interview.

However, this course focuses primarily on the HR portion of the data science interview process.

Since both interview types share similar high-level workflows, focusing on HR interviews allows us to simplify the application while preserving the essential development concepts.

### Adding Personal Information

The next activity involves collecting the user's personal information.

This information includes:

- Name.
- Previous experience.
- Relevant skills.

This activity is represented by a rounded rectangle labeled `Add Personal Information`.

The collected information will be incorporated into the interview prompt to help generate personalized interview questions.

### Selecting a Position and Level

After providing their personal information, users must select the position and experience level they are targeting.

The available experience levels include:

- Junior.
- Mid-level.
- Senior.

This information allows the interview simulator to tailor questions to the user's desired position and experience level.

### Selecting a Company

The next stage involves selecting the company for which the user wants to simulate an interview.

The final version of the application will provide three options.

#### Option 1: Select an Existing Company

Using the database discussed in previous lessons, users can select an existing company.

The application can use information about the selected company, its industry, and the desired position to generate relevant interview questions.

#### Option 2: Create a Custom Company

To provide greater flexibility, users can create a custom company that does not already exist in the application's database.

When selecting this option, users must provide relevant information, including:

- Industry name.
- Company description.
- Required qualifications.

This information will be incorporated into the interview prompt, allowing the model to generate questions tailored to the custom company.

#### Option 3: Start a Standard Interview

Users who do not have a specific company in mind, or who prefer a more generalized interview experience, can select the standard interview option.

This option allows users to proceed without specifying a company.

The interview will instead use common but relevant questions.

After the user selects one of these three options and completes the necessary setup, the alternative paths converge into the interview phase.

---

## 5. Conducting the Interview

Once the setup process is complete, the application moves to the core activity: conducting the interview.

The interview simulator will present the user with six HR interview questions.

The questions will be generated using two approaches:

- Two questions will be based on predefined interview questions retrieved from the database.
- The remaining four questions will be generated based on the user's personal information and the conversation flow.

This approach combines predefined interview questions with dynamically generated questions to create a personalized and realistic interview experience.

After the user has answered all six questions, the application proceeds to the evaluation phase.

---

## 6. Interview Feedback and Scoring

After completing the interview, the user will be redirected to a screen displaying their score and feedback.

The evaluation component will analyze the interviewee's responses and provide:

- An overall performance score.
- Feedback on the user's performance.
- Insights into areas for improvement.

This feedback allows users to better understand their interview performance and identify areas that require additional preparation.

---

## 7. Post-Interview Options

After reviewing their feedback, users will encounter another decision point that determines their next action.

### Option 1: Retry the Interview

Users can retry the interview using the same settings.

The application will retain the previously selected:

- Personal information.
- Position.
- Experience level.
- Company.

This allows users to practice another interview without repeating the setup process.

### Option 2: Restart the Process

Users can restart the entire process.

This returns them to the beginning of the application workflow, allowing them to configure a new interview.

### End Point

The end point represents the conclusion of the interview process when the user finishes interacting with the application.

Retrying or restarting the interview returns the user to an earlier stage of the workflow rather than immediately terminating the process.

With these activities and decision points established, we have a clear vision of the intended workflow for the final version of the HR interview simulator.

---

## 8. Simplifying the Activity Diagram for the Prototype

For the prototype, we will simplify the activity diagram by focusing on the application's core functionality.

This involves removing some of the more complex options available in the final version.

### Features Included in the Prototype

The prototype will allow users to:

- Provide personal information.
- Select a position.
- Select an experience level.
- Select an existing company from the database.
- Complete a six-question HR interview.
- Receive a performance score and feedback.
- Restart the interview setup process.

### Features Excluded from the Prototype

The following features will not be included in the initial prototype:

- Creating custom companies.
- Starting standard interviews without selecting a company.
- Retrying an interview using the same settings.

By removing these additional options, we can concentrate on implementing the essential functionality while maintaining the core interview workflow.

### Prototype vs. Final Product

| Feature | Prototype | Final Product |
| --- | --- | --- |
| Personal information collection | Yes | Yes |
| Position selection | Yes | Yes |
| Experience level selection | Yes | Yes |
| Existing company selection | Yes | Yes |
| Custom company creation | No | Yes |
| Standard interview | No | Yes |
| Six-question HR interview | Yes | Yes |
| Feedback and scoring | Yes | Yes |
| Retry with the same settings | No | Yes |
| Restart the process | Yes | Yes |

---

## 9. Interview Tool Implementation Workflow

Throughout the planning stage, we have progressed from establishing the application's requirements to designing its architecture and workflow using activity diagrams.

These steps have allowed us to visualize and refine how artificial intelligence will be integrated into the application.

The implementation of the interview simulator will follow four main stages.

### Stage 1: User Information Collection

The application begins by collecting the necessary information about the user.

This includes:

- Name.
- Previous experience.
- Relevant skills.
- Desired position.
- Experience level.
- Selected company.

Collecting this information establishes the foundation for a personalized interview experience.

### Stage 2: Predefined Question Retrieval

The application retrieves two relevant interview questions from the database.

These questions are incorporated into the interview prompt.

The selection of predefined questions helps maintain relevance while allowing variation between interviews.

Once the prompt has been constructed, the application proceeds to the interview execution stage.

### Stage 3: Interview Execution

The application will use the GPT-4o model selected during the course to conduct the interview.

The model will simulate a real-world HR interview by generating relevant questions and responding to the interviewee's answers.

The interview will consist of six questions, combining questions based on predefined database entries with dynamically generated questions.

This approach is intended to make the interview experience personalized, realistic, and engaging.

### Stage 4: Feedback and Scoring

After the interview has been completed, the application captures the entire chat history.

The chat history is then provided to the evaluation LLM along with a separate predefined evaluation prompt.

The evaluation component generates:

- An overall interview performance score.
- Feedback on the user's responses.
- Insights into areas for improvement.

The score represents an assessment of the user's simulated interview performance rather than a prediction of an actual hiring decision.

---

## 10. Conclusion

The level of detail included in an activity diagram can vary depending on the requirements and complexity of the application.

When planning and developing applications, developers can customize their activity diagrams by:

- Exploring different diagram layouts.
- Adding additional decision points.
- Incorporating additional user interactions.
- Adjusting the level of detail to represent the application's complexity.

Activity diagrams provide a structured way to visualize application workflows before implementation begins.

Throughout this planning stage, we have established the application's requirements, selected an LLM, developed prompt templates, designed the database structure, and mapped the application's workflow.

The next stage of development involves building a simplified version of the application, commonly referred to as a prototype.

The prototype will allow us to test our concepts in practical scenarios and refine the application based on user interactions and feedback.
