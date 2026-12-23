# Prompt Engineering and Testing

## 1. Introduction

Now that we are familiar with OpenAI Playground and the available model parameters, we can explore prompt engineering.

Prompt engineering is a broad topic. In this lesson, we will focus on the most essential concepts and best practices.

After covering the theoretical concepts, we will test and refine our interview simulator's system prompt using OpenAI Playground.

---

## 2. What Is Prompt Engineering?

Prompt engineering is the process of designing, testing, and refining prompts to effectively interact with AI models.

The goal is to create inputs that produce accurate, relevant, and valuable outputs.

This involves understanding how a model responds to different prompts and adjusting the following elements:

- Wording.
- Structure.
- Instructions.
- Context.

By refining these elements, developers can improve the quality of generated responses and make better use of the model's capabilities.

---

## 3. Prompt Engineering Best Practices

### Be Clear and Concise

Being as clear and concise as possible is essential when creating effective prompts.

Avoid unnecessary words or overly complex language that may confuse the model.

Think of prompt engineering as providing instructions to someone who may not have access to the same context or information that you do.

Clear and straightforward instructions generally produce more useful and relevant responses.

### Request Structured Responses

Requesting structured responses using formats such as JSON or HTML can improve the consistency and usability of model-generated outputs.

A good practice is to provide a template that demonstrates the expected output structure, along with instructions explaining what each field should contain.

For example, imagine that we are developing a program that automatically responds to emails.

The model's response must follow a specific format so that the application can extract the generated information and insert it into an email.

#### Example Prompt

```text
You are a helpful tool that answers emails.

You are provided with the following email:

{unreadEmail}

Your response should be in JSON format using the following fields:

- email: Extract the sender's email address from unreadEmail.
- name: Extract the sender's name.
- subject: Write the response subject.
- content: Write your response, ending with
  "Best regards, John Green".

Use the following structure:

{
    "email": "",
    "name": "",
    "subject": "",
    "content": ""
}
```

The prompt begins by clearly defining the model's purpose, followed by instructions describing the expected output format.

Each field has a specific responsibility.

| Field | Description |
| --- | --- |
| `email` | The sender's email address extracted from the original email. |
| `name` | The sender's name. |
| `subject` | The subject of the generated email response. |
| `content` | The generated email response, including the specified closing statement. |

Providing this structure makes it easier for the application to process the model's response.

Instructions explaining each field should be placed outside the JSON structure because standard JSON does not support comments.

Requesting JSON through a prompt does not guarantee that the model will always return valid JSON.

---

## 4. Few-Shot Prompting

Few-shot prompting involves providing the model with a small number of examples demonstrating how a task should be completed.

These examples guide the model toward the desired response format, style, and behavior before it attempts the task independently.

The model uses the examples as context without updating its underlying model parameters.

For example, imagine that we are developing a program that generates a quote based on a given theme.

Our prompt can include three examples, each containing a theme and a corresponding quote.

### Example Prompt

```text
Theme: Perseverance
Quote: "The harder the struggle, the more glorious the triumph.
Persevere and find your inner strength."

Theme: Success
Quote: "Success is not the key to happiness. Happiness is the key
to success. If you love what you are doing, you will be successful."

Theme: Courage
Quote: "Courage doesn't mean you don't get afraid. Courage means
you don't let fear stop you."

Theme: [User's Theme]
Quote: [Generated Quote]
```

The final portion of the prompt provides a placeholder for the user's theme and the corresponding generated quote.

By providing examples, we demonstrate:

- The relationship between the theme and the quote.
- The expected response structure.
- The desired writing style.

This helps guide the model toward generating a new quote that matches the user's selected theme.

---

## 5. Specify the Necessary Steps to Complete a Task

Outlining the steps required to complete a task can help the model generate more organized, coherent, and accurate responses.

Instead of providing a broad instruction, we can divide the task into a sequence of clearly defined actions.

Returning to our automated email response example, we can instruct the model to:

1. Extract the sender's email address and name.
2. Generate an appropriate response subject.
3. Draft a response with a specified closing statement.
4. Organize the information into a structured JSON format.

### Example Prompt

```text
1. Extract the email address and sender's name from unreadEmail.

2. Write the response subject.

3. Write the response, ending with "Best regards, John Green."

4. Organize all information using the following JSON structure:

{
    "email": "",
    "name": "",
    "subject": "",
    "content": ""
}
```

Breaking the task into individual steps provides clearer guidance about what the model is expected to accomplish.

### Provide Explicit Instructions and Restrictions

It is also important to clearly specify what the model should and should not do.

Examples of explicit instructions include:

- Give me only whole numbers.
- Do not write anything after the JSON.
- Respond only in bullet points.
- Do not include any personal opinions.

These instructions help establish boundaries for the generated response and reduce ambiguity.

However, explicit instructions do not guarantee that the model will always follow them correctly.

---

## 6. Allocate Complex Tasks Across Multiple LLM Components

When a task becomes more complex, consider dividing it into multiple specialized LLM components.

This approach can help manage complexity and improve the consistency and quality of generated outputs.

In our interview simulator, the application must perform several responsibilities:

- Conduct the interview.
- Maintain the conversation flow.
- Keep track of interview messages.
- Evaluate the interviewee's responses.
- Generate feedback.

Attempting to manage all these responsibilities using a single prompt may introduce unnecessary complexity.

Therefore, we will divide the process into two separate prompts.

### Interview Prompt

The first prompt focuses on conducting the interview.

Its responsibilities include:

- Generating relevant interview questions.
- Maintaining a natural conversation flow.
- Ensuring that the necessary interview questions are asked.

### Evaluation Prompt

The second prompt focuses on evaluating the completed interview.

Its responsibilities include:

- Analyzing the interviewee's responses.
- Evaluating the user's performance.
- Generating feedback.

### Benefits of Separating Tasks

By dividing these responsibilities between separate LLM components, we can potentially achieve:

- Improved task specialization.
- Reduced prompt complexity.
- Greater control over the interview process.
- More focused evaluations.
- More efficient token usage.

The actual performance and token efficiency depend on how the application is implemented.

The two components may use the same underlying language model or different models.

---

## 7. Balance Reproducibility and Creativity

Finding the right balance between reproducibility and creativity is an important aspect of prompt engineering.

### Reproducibility

Reproducibility refers to the ability to produce consistent or similar results when performing the same task multiple times.

Clear instructions and appropriate model settings can help reduce unwanted variability.

However, identical prompts do not necessarily guarantee identical responses.

### Creativity

Language models can generate original ideas and responses that may be valuable for creative tasks.

Allowing the model some flexibility can help produce:

- Original ideas.
- Varied responses.
- More natural conversations.

### Hallucinations

Hallucinations occur when a language model generates information that appears believable but is incorrect, fabricated, or unsupported.

Although creative generation can be beneficial, it is important to distinguish creativity from hallucinations.

Creativity is useful when generating original content, while hallucinations can introduce incorrect information into an application.

Finding the appropriate balance between guidance and flexibility helps developers benefit from creative responses while reducing undesirable model behavior.

We will explore hallucinations in greater detail during a later section of the course.

---

## 8. Prompt Engineering Is an Iterative Process

Developing an effective prompt is rarely a one-time task.

Prompt engineering is an iterative process that involves creating an initial prompt, observing the model's behavior, and refining the instructions based on the generated responses.

The process typically involves:

1. Creating an initial prompt.
2. Testing the prompt.
3. Evaluating the generated responses.
4. Identifying problems or inconsistencies.
5. Refining the prompt.
6. Repeating the testing process.

According to the course instructor, more than one month was dedicated to refining the interview simulator's prompts, using more than seven million tokens during the development process.

This example demonstrates that developing reliable prompts can require significant experimentation, testing, and refinement.

---

## 9. Testing Prompts in OpenAI Playground

Now that we have explored the fundamental principles of prompt engineering, we can apply these concepts by testing our interview simulator's system prompt in OpenAI Playground.

Testing is an important step in prompt development because it allows us to evaluate whether our instructions produce the intended behavior.

We will begin by taking the interview prompt developed during the previous section and placing it into the system message field in OpenAI Playground.

### Original Interview Prompt Template

```text
You are an HR executive for the company {Company}. You are
interviewing a user named {Name} for the position {Position}
at level {Level}.

The interviewee has the following experience: {Experience}.

The interviewee possesses the following skills: {Skills}.

Use these details to create two of your questions: {Questions}.

Chat history: {Chat_history}.
```

The curly brackets represent placeholders where dynamic information will be inserted during the application's execution.

To test the prompt, we must replace these placeholders with sample data that simulates a realistic interview scenario.

---

## 10. Preparing Sample Interview Data

We will use the following sample information to test the interview prompt.

### Interviewee Information

| Field | Sample Value |
| --- | --- |
| Company | Amazon |
| Name | Olivia |
| Position | Data Scientist |
| Level | Junior |
| Experience | None |
| Skills | Python, Machine Learning, and Data Analysis |

### Predefined Interview Questions

We will also provide two predefined interview questions to simulate the information retrieved from our application's database.

#### Question 1

```text
Can you share an example of a data-related problem you
encountered and how you approached solving it?
```

#### Question 2

```text
How do you prioritize tasks when working on multiple
data projects with tight deadlines?
```

### Model Configuration

| Parameter | Value |
| --- | ---: |
| Temperature | 1.0 |
| Top P | 1.0 |

These settings were selected during the lesson to encourage creativity, response variety, and a more natural interview conversation.

They represent experimental settings rather than guaranteed optimal values.

### Chat History

For this test, we will remove the `Chat_history` placeholder because the Playground conversation already provides previous messages as context.

This allows us to test the conversational behavior without manually inserting the chat history into the system prompt.

---

## 11. Testing the Original Interview Prompt

After configuring the system prompt and replacing the placeholders with sample data, we can begin testing the interview simulator.

### User Message

```text
Hello my name is Olivia!
```

### Example 1: Multiple Questions Presented Together

The model generated the following response:

```text
Hi Olivia! It's great to meet you. Let's dive into a couple
of questions related to the Data Scientist position.

Can you share an example of a data-related problem you
encountered and how you approached solving it?

How do you prioritize tasks when working on multiple data
projects with tight deadlines?
```

### Observations

The model successfully:

- Recognized the interviewee's name.
- Identified the desired position.
- Presented the predefined interview questions.

However, the model generated both interview questions within a single response.

This behavior does not align with our intended interview experience.

Instead of presenting one question and waiting for the interviewee's response, the model treats the questions as a single batch.

This limits the natural back-and-forth conversation that we want to achieve.

### Example 2: More Personalized Introduction

Using the same prompt, the model generated another response:

```text
Hello Olivia! It's great to meet you. Thank you for being
here today for the Data Scientist position at Amazon. I see
that you have skills in Python, Machine Learning, and Data
Analysis, which are very relevant to the role.

To start off, could you share an example of a data-related
problem you encountered and how you approached solving it?
Additionally, I'd love to hear about how you prioritize
tasks when working on multiple data projects with tight
deadlines.
```

### Observations

The second response provides a more personalized introduction by referencing:

- The interviewee's name.
- The selected company.
- The desired position.
- The interviewee's relevant skills.

Although the introduction is more natural and personalized, the model still presents both interview questions within the same response.

Therefore, the original prompt does not consistently produce the intended interview flow.

These examples demonstrate how the same prompt can produce different responses while still exhibiting similar behavioral problems.

---

## 12. Refining the Interview Prompt

To improve the interview experience, we need to provide more explicit instructions about how the model should present its questions.

We can accomplish this by adding the following instruction to the end of the system prompt:

```text
Ask each question individually, creating a conversational
flow rather than presenting all the questions simultaneously.
```

This instruction clarifies that the model should present interview questions individually rather than generating multiple questions in a single response.

### Updated Interview Prompt Template

```text
You are an HR executive for the company {Company}. You are
interviewing a user named {Name} for the position {Position}
at level {Level}.

The interviewee has the following experience: {Experience}.

The interviewee possesses the following skills: {Skills}.

Use these details to create two of your questions: {Questions}.

Chat history: {Chat_history}.

Ask each question individually, creating a conversational
flow rather than presenting all the questions simultaneously.
```

When testing this template in OpenAI Playground, the `Chat_history` placeholder can be omitted because previous conversation messages are already available as context.

### Model Response After Refinement

After adding the new instruction, the model generated the following response:

```text
Hi Olivia! It's great to meet you. I see that you're
interested in the Junior Data Scientist position. Can you
share an example of a data-related problem you encountered
and how you approached solving it?
```

### Observations

The updated response demonstrates several improvements:

- The model greets the interviewee.
- The model acknowledges the desired position and experience level.
- The model presents only one interview question.
- The response better supports a natural conversational flow.

This behavior allows the interviewee to answer the first question before the conversation proceeds to the next question.

The interviewer can then use previous responses as context when generating subsequent questions.

Although this example demonstrates improved behavior, additional testing is necessary to determine whether the model consistently follows the updated instructions throughout an entire interview.

---

## 13. Comparing the Prompt Results

| Evaluation Criteria | Example 1 | Example 2 | Refined Prompt |
| --- | --- | --- | --- |
| Recognizes the interviewee's name | Yes | Yes | Yes |
| References the desired position | Yes | Yes | Yes |
| References the selected company | No | Yes | No |
| References the interviewee's skills | No | Yes | No |
| Presents only one question | No | No | Yes |
| Supports the intended conversational flow | Limited | Limited | Improved |

The comparison demonstrates how a small adjustment to the system prompt can significantly influence the model's behavior.

The refined prompt better supports the intended interview structure by explicitly instructing the model to present questions individually.

---

## 14. Hands-On Exercise

To further evaluate and improve the interview prompt, complete the following exercises:

1. Run mock interviews to observe how the prompt changes affect the conversation flow.
2. Experiment with further adjustments to the system prompt.

Testing in OpenAI Playground involves more than verifying whether a prompt produces an acceptable response.

It also involves refining and optimizing the prompt through experimentation.

Developers should experiment with different inputs, adjust model settings, and observe how small changes influence generated responses.

This iterative process is essential for developing prompts that are both functional and effective.

---

## 15. Conclusion

Prompt engineering is an essential component of developing effective LLM-powered applications.

Throughout this lesson, we explored several important prompt engineering techniques:

- Writing clear and concise instructions.
- Requesting structured responses.
- Applying few-shot prompting.
- Specifying the steps required to complete a task.
- Providing explicit instructions and restrictions.
- Dividing complex tasks across specialized LLM components.
- Balancing reproducibility and creativity.
- Iteratively testing and refining prompts.

We also tested our interview simulator's system prompt using OpenAI Playground and identified a problem with the model presenting multiple interview questions simultaneously.

By adding a clear instruction requiring the model to present questions individually, we improved the conversational structure of the interview.

With the theoretical concepts and initial prompt testing completed, the next step is to begin developing our interview simulator prototype using Streamlit.