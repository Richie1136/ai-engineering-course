
# Database Design

## 1. Introduction

Understanding the database structure reveals how the application functions behind the scenes and provides a foundation for designing a similar database for future projects.

Before examining the database used in our interview simulator, it is important to understand several fundamental database concepts.

---

## 2. Database Fundamentals

### Primary Key

A primary key is a unique identifier for each record in a database table.

A primary key can consist of one or more columns and must satisfy the following requirements:

- Each primary key value must be unique.
- Primary key columns cannot contain NULL values.

Primary keys allow individual records within a database table to be uniquely identified.

### Foreign Key

A foreign key is a column or group of columns in a database table that references a primary key or another unique key in another table or the same table.

Foreign keys establish connections between database tables and help maintain relationships between records.

Unlike primary keys, foreign key values do not necessarily need to be unique within their own table.

---

## 3. Database Relationships

Database relationships describe how tables within a database are connected, often through the use of primary and foreign keys.

There are three main types of database relationships.

### One-to-One Relationship

A one-to-one relationship occurs when each record in one table can be associated with at most one record in another table, and vice versa.

### One-to-Many Relationship

A one-to-many relationship occurs when a single record in one table can be associated with multiple records in another table.

However, each associated record in the second table references a single record in the first table.

### Many-to-Many Relationship

A many-to-many relationship occurs when multiple records in one table can be associated with multiple records in another table, and vice versa.

This type of relationship is typically implemented using a third table, known as a junction table or join table.

The junction table contains foreign keys that reference the primary keys of the two related tables.

---

## 4. Interview Simulator Database Structure

The database used in our interview simulator consists of four main tables:

1. Positions
2. Industries
3. Companies
4. Questions

These tables organize information about available positions, industries, companies, and interview questions.

### Positions Table

The Positions table contains ten positions related to courses offered on the 365 platform.

The table consists of the following fields:

| Field | Key Type | Description |
| --- | --- | --- |
| Position ID | Primary Key | Uniquely identifies each position. |
| Position Name | | Stores the name of the position. |

The Position ID serves as the primary key, allowing each position to be uniquely identified within the database.

### Industries Table

The Industries table contains industries relevant to the field of data science.

The table consists of the following fields:

| Field | Key Type | Description |
| --- | --- | --- |
| Industry ID | Primary Key | Uniquely identifies each industry. |
| Industry Name | | Stores the name of the industry. |

The Industry ID serves as the primary key, allowing each industry to be uniquely identified within the database.

### Companies Table

The Companies table contains information about companies and their associated industries.

The table consists of the following fields:

| Field | Key Type | Description |
| --- | --- | --- |
| Company ID | Primary Key | Uniquely identifies each company. |
| Company Name | | Stores the name of the company. |
| Industry ID | Foreign Key | References the Industry ID in the Industries table. |

The Industry ID serves as a foreign key, establishing a relationship between the Companies and Industries tables.

This represents a one-to-many relationship:

- One industry can be associated with multiple companies.
- Each company is associated with one industry in the described database design.

### Questions Table

The Questions table is one of the most dynamic tables in the database because it stores interview questions associated with specific positions and companies.

The table consists of the following fields:

| Field | Key Type | Description |
| --- | --- | --- |
| Question ID | Primary Key | Uniquely identifies each interview question. |
| Question Text | | Stores the content of the interview question. |
| Position ID | Foreign Key | References the Position ID in the Positions table. |
| Company ID | Foreign Key | References the Company ID in the Companies table. |

The Position ID and Company ID serve as foreign keys, establishing relationships between the Questions table and the Positions and Companies tables.

These relationships allow:

- One position to be associated with multiple interview questions.
- One company to be associated with multiple interview questions.

This database structure allows the application to retrieve relevant interview questions based on the position and company selected by the user.

---

## 5. Database Relationship Summary

The interview simulator database contains three primary one-to-many relationships.

| Parent Table | Related Table | Relationship | Foreign Key |
| --- | --- | --- | --- |
| Industries | Companies | One-to-Many | Industry ID |
| Positions | Questions | One-to-Many | Position ID |
| Companies | Questions | One-to-Many | Company ID |

These relationships allow the application to organize companies by industry and associate interview questions with specific positions and companies.

---

## 6. Conclusion

We now have a solid understanding of the database structure that will be used in our interview simulator, along with a clear understanding of how our prompts are structured.

The database provides the foundation for retrieving relevant interview questions based on the user's selected position and company.

Together, the database structure and prompt templates support the development of a personalized and realistic interview simulation.