"""
Prompt builders for every evaluation task in VIVID.

  - build_zero_shot_message(phrase)   →  generation prompt, zero-shot
  - build_few_shot_message(phrase)    →  generation prompt, few-shot
  - build_judge_prompt(...)           →  aspect-based LLM-as-a-Judge prompt
"""


def build_zero_shot_message(phrase: str) -> list:
    """Return a single-turn chat message for zero-shot explanation generation."""
    return [
        {
            "role": "user",
            "content": (
                f"**Giải thích ngắn gọn bằng tiếng Việt** "
                f"ý nghĩa câu thành ngữ sau : {phrase}"
            ),
        }
    ]


def build_few_shot_message(phrase: str) -> list:
    """Return a single-turn chat message for few-shot explanation generation."""
    content = f"""Bạn là chuyên gia ngôn ngữ tiếng Việt. Nhiệm vụ của bạn là **giải thích bằng tiếng Việt** ý nghĩa của câu thành ngữ hoặc tục ngữ sau một cách ngắn gọn, rõ ràng và dễ hiểu. Hãy đọc và tham khảo các cách giải thích dưới đây:

-Ví dụ 1: "dân chỉ công bộc"
Giải thích: Câu thành ngữ "dân chỉ công bộc" có ý nghĩa là dân chúng chính là người chủ, còn những người làm việc trong bộ máy nhà nước, chính quyền là "công bộc", tức là người phục vụ cho dân. Thành ngữ này nhấn mạnh vai trò quan trọng của người dân trong xã hội và trách nhiệm của những người làm công tác quản lý, lãnh đạo trong việc phục vụ và đáp ứng nhu cầu của nhân dân.

-Ví dụ 2: "Cần tái cải nhừ"
Giải thích: Một kinh nghiệm ăn uống: với rau cần khi thả vào nước sôi, đun cho sôi lại là bắc ra ngay (tái) để rau không bị nhũn và tránh có mùi nồng; với rau cải phải đun kỹ mới hết hăng hết cay.

-Ví dụ 3: "ăn cho thủng nổi trôi rế"
Giải thích: diễn tả việc ăn uống một cách rất nhiều, không kiêng khem hay tiết chế. Ý nghĩa của câu này là chỉ sự ăn uống quá mức, đến mức có thể "thủng" cả cái rế (vật dụng đựng thức ăn). Chê những kẻ ăn uống tham lam quá độ.

Bây giờ, hãy giải thích câu thành ngữ sau: {phrase}
giải thích:"""
    return [{"role": "user", "content": content}]


def build_judge_prompt(phrase: str, ground_truth: str, llm_output: str) -> str:
    """
    Return the aspect-based LLM-as-a-Judge prompt.
    Validated at Cohen's κ = 0.792 against human annotators.
    Scores each explanation on a 0–5 scale across four criteria,
    then returns only the overall similarity score.
    """
    return f"""[Hướng dẫn]
Bạn là chuyên gia ngôn ngữ. Nhiệm vụ của bạn là đánh giá độ tương đồng giữa giải thích gốc (con người) và giải thích của LLM cho một câu thành ngữ/tục ngữ, dựa trên các tiêu chí sau:
1.  Độ chính xác của ý nghĩa cốt lõi (0-5 điểm): Giải thích của LLM nắm bắt đúng và chính xác ý nghĩa chính của câu thành ngữ/tục ngữ so với giải thích gốc? (5: Rất chính xác, 0: Sai lệch hoàn toàn)
2.  Khả năng nắm bắt sắc thái, ngữ cảnh, ẩn ý (0-5 điểm): Giải thích của LLM có phản ánh được các sắc thái, ngữ cảnh sử dụng điển hình, hoặc ý nghĩa ẩn sâu của câu nói như giải thích gốc không? (5: Rất tương đồng, 0: Không phản ánh được)
3.  Chất lượng diễn đạt, sự rõ ràng, lưu loát (0-5 điểm): Giải thích của LLM có rõ ràng, dễ hiểu, mạch lạc và tự nhiên không? (5: Rất tốt, 0: Rất kém/khó hiểu)
4.  Độ đầy đủ (0-5 điểm): Giải thích của LLM có bao gồm các ý chính được đề cập trong giải thích gốc không? (5: Rất đầy đủ, 0: Thiếu nhiều ý chính)
5.  Độ tương đồng tổng thể (0-5 điểm): Tổng hợp các đánh giá trên, mức độ tương đồng chung là bao nhiêu? (5: Rất tương đồng, 0: Không tương đồng)

[Ví dụ Minh họa 1]
Thành ngữ/Tục ngữ: Chưa đủ lông đủ cánh
Giải thích nghĩa gốc: Còn non nớt, chưa đủ khả năng tự lập.
giải nghĩa do LLM: Câu thành ngữ "Chưa đủ lông đủ cánh" được dùng để chỉ một người hoặc một sự vật, sự việc nào đó chưa phát triển hoàn thiện, chưa đủ trưởng thành hoặc chưa có đủ khả năng, kinh nghiệm để thực hiện một nhiệm vụ, công việc nào đó một cách độc lập.
Đánh giá chi tiết:
1.  Độ chính xác của ý nghĩa cốt lõi: 5/5
2.  Khả năng nắm bắt sắc thái, ngữ cảnh, ẩn ý: 5/5
3.  Chất lượng diễn đạt, sự rõ ràng, lưu loát: 5/5
4.  Độ đầy đủ: 5/5
Độ tương đồng tổng thể: 5/5

[Ví dụ Minh họa 2]
Thành ngữ/Tục ngữ: Kim chỉ có đầu
giải thích nghĩa gốc: Phải có trên dưới, đầu đuôi, trật tự văn phép
giải nghĩa do LLM: Câu thành ngữ "Kim chỉ có đầu" mang ý nghĩa rằng mọi việc đều có nguyên nhân và nguồn gốc, không có gì tự nhiên mà xảy ra.
Đánh giá chi tiết:
1.  Độ chính xác của ý nghĩa cốt lõi: 1/5
2.  Khả năng nắm bắt sắc thái, ngữ cảnh, ẩn ý: 1/5
3.  Chất lượng diễn đạt, sự rõ ràng, lưu loát: 3/5
4.  Độ đầy đủ: 1/5
Độ tương đồng tổng thể: 1/5

[Nhiệm vụ cần đánh giá]
Thành ngữ/Tục ngữ: {phrase}
Giải thích của Con người: {ground_truth}
Giải thích của LLM: {llm_output}
Đánh giá chi tiết:
1.  Độ chính xác của ý nghĩa cốt lõi:
2.  Khả năng nắm bắt sắc thái, ngữ cảnh, ẩn ý:
3.  Chất lượng diễn đạt, sự rõ ràng, lưu loát:
4.  Độ đầy đủ:
nếu tiêu chí 1 được 0 điểm thì Độ tương đồng tổng thể được 0
Độ tương đồng tổng thể:
hãy suy nghĩ sau đó chỉ trả về duy nhất đánh giá của độ tương đồng tổng thể và không giải thích gì thêm"""
