Worked examples for this schema. Use the same answer format for the final question.

Example question: Give the distinct course codes for Winter offerings taught by faculty who joined before 2020.

```sql
SELECT DISTINCT c.code
FROM courses AS c
JOIN offerings AS o ON o.course_id = c.course_id
JOIN faculty AS f ON f.fac_id = o.fac_id
WHERE o.semester = 'Winter' AND f.join_year < 2020;
```

Example question: For each program with more than 10 students from Kerala, give the program and the average CGPA of those students.

```sql
SELECT program, AVG(cgpa)
FROM students
WHERE home_state = 'Kerala'
GROUP BY program
HAVING COUNT(*) > 10;
```
