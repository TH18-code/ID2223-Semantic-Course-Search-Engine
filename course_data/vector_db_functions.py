def get_semantic_properties(course):
    """Returns 3 text chunks (info, admin, examination) and 3 booleans
    for semantic information (has_semantic_info, has_semantic_admin, has_semantic_examination)"""

    # AI disclaimer: strings generated with codex based on my example of the info string (it added the or check as well)
    info_string = (
        f"course name: {course['name'] or ''}\n"
        f"main subject: {course['main_subject'] or ''}\n"
        f"department: {course['department'] or ''}\n"
        f"description: {course['description'] or ''}\n"
        f"course content: {course['course_content'] or ''}\n"
        f"learning outcomes: {course['learning_outcomes'] or ''}\n"
        f"literature: {course['literature'] or ''}"
    )

    admin_string = (
        f"eligibility: {course['eligibility'] or ''}\n"
        f"prerequisites: {course['prerequisites'] or ''}\n"
        f"recommended prerequisites: {course['recommended_prerequisites'] or ''}\n"
        f"course structure: {course['course_structure'] or ''}\n"
        f"supplemental information: {course['supplemental_information'] or ''}"
    )

    examination_string = (
        f"examination: {course['examination'] or ''}\n"
        f"examination comments: {course['examination_comments'] or ''}\n"
        f"final grade requirements: {course['final_grade_requirements'] or ''}"
    )

    # has_semantic__xxx is false if none of the main text parts are included
    # for info (content, leaning outcome, description), admin and examination (none of all the text elements)
    # AI disclaimer: Boolean checks generated with Codex based on my comments above.
    has_semantic_info = any((course[field] or '').strip() for field in (
        'course_content', 'learning_outcomes', 'description'
    ))
    has_semantic_admin = any((course[field] or '').strip() for field in (
        'eligibility', 'prerequisites', 'recommended_prerequisites',
        'course_structure', 'supplemental_information'
    ))
    has_semantic_examination = any((course[field] or '').strip() for field in (
        'examination', 'examination_comments', 'final_grade_requirements'
    ))

    return (course['code'], info_string, admin_string, examination_string,
            has_semantic_info, has_semantic_admin, has_semantic_examination)