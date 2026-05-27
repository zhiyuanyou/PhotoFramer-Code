import random


zoomin_examples = [
    (
        "To enhance the composition, zoom in to tightly frame the lighthouse and the surrounding greenery on the slope. "
        "Exclude the tall metal pole on the right and the construction equipment at the bottom, as they distract from the subject. "
        "Center the lighthouse slightly off to the right to follow the rule of thirds, while preserving the diagonal flow of the hill to maintain depth and visual interest. "
        "This crop draws focus to the architectural and natural elements, creating a cleaner, more balanced, and aesthetically pleasing image."
    ),
    (
        "To enhance the composition, reframe the image so that key visual elements align along the diagonal axis from corner to corner. "
        "Position the clock slightly off-center, allowing the cherubs to naturally follow a downward-left to upward-right flow. "
        "This diagonal arrangement introduces dynamic tension and guides the viewer's gaze across the frame. "
        "Avoid placing the bright overhead light at the top center, as it disrupts the directional flow. "
        "Emphasizing the diagonal structure strengthens visual movement and adds depth, resulting in a more balanced and compelling composition."
    ),
    (
        "Zoom in to center the clock tower and upper rooflines while excluding the distracting overhead wires and transformer elements on the far left and right. "
        "This crop emphasizes the contrast between the geometric structure of the building and the soft arc of the rainbow in the background. "
        "Keeping the tower slightly off-center aligns with the rule of thirds, and tightening the frame draws the viewer's eye directly to the clock and the atmospheric lighting. "
        "The simplified composition enhances visual clarity and highlights the harmony between industrial architecture and natural phenomena."
    ),
    (
        "Framing closer around the lighthouse and its surrounding greenery enhances visual focus and eliminates distractions. "
        "Removing the tall pole on the right and the construction equipment below helps declutter the frame. "
        "Placing the lighthouse slightly to the right aligns with the rule of thirds, while the diagonal slope of the hill adds depth and directional flow. "
        "This refined framing highlights the harmony between the man-made structure and the natural setting, resulting in a cleaner, more balanced, and visually compelling composition."
    ),
]


def get_zoomin_prompt():
    base_prompt = (
        "The first image is {word_1_2} {word_1_1} image. "
        "The second image is {word_2} version of it, showing improved composition and aesthetics. "
        "Write a paragraph describing how to {word_3_1} the framing of the {word_1_1} image to enhance the composition. "
        "Provide specific and detailed reasons for the {word_3_2}. "
        "Assume only the {word_1_1} image is given. "
        "Do not refer to \"first\" or \"second\" image. "
        "Keep the paragraph concise and under 100 words."
    )
    candidates_1_1 = ["large", "original"]
    candidates_1_2 = ["a", "an"]
    idx_1 = random.choice(range(len(candidates_1_2)))
    candidates_2 = ["a reframed", "a zoom-in", "a cropped", "an adjusted"]
    idx_2 = random.choice(range(len(candidates_2)))
    candidates_3_1 = ["change", "adjust", "modify"]
    candidates_3_2 = ["change", "adjustment", "modification"]
    idx_3 = random.choice(range(len(candidates_3_2)))

    base_prompt = base_prompt.format(
        word_1_1=candidates_1_1[idx_1],
        word_1_2=candidates_1_2[idx_1],
        word_2=candidates_2[idx_2],
        word_3_1=candidates_3_1[idx_3],
        word_3_2=candidates_3_2[idx_3],
    )

    examples_select = random.sample(zoomin_examples, 2)
    prompt = base_prompt + "\n\n" + "Two examples are given for reference:\n" + "\n".join(examples_select)

    return prompt


shift_examples = [
    (
        "Straighten the tilted horizon to restore visual stability and a natural sense of balance. "
        "Reframe the shot to place the fishing boat slightly off-center, aligning it with the rule of thirds for stronger focal emphasis. "
        "Preserve the distant vessels and dramatic cloud textures, which add depth and atmosphere. "
        "Removing the extreme diagonal tilt reduces disorientation and allows the viewer's eye to travel calmly across the scene. "
        "This adjustment creates a more harmonious, grounded, and visually coherent composition while maintaining the openness of the seascape."
    ),
    (
        "Shift the framing to include more space above the train, capturing the sky and distant landscape. "
        "This adjustment enhances the sense of depth and balance, while also highlighting the full length and direction of the train's movement. "
        "Including the distant village and soft horizon adds visual interest and narrative context. "
        "The wider view prevents the locomotive from feeling cramped at the edge and emphasizes the scale and linear motion of the composition, resulting in a more open, engaging, and visually satisfying image."
    ),
    (
        "Shift the framing to include the full head of the statue, which is currently cropped. "
        "Completing the figure restores visual integrity and strengthens the connection between foreground and background. "
        "This adjustment also places the statue off-center, allowing the skyline to emerge more clearly from behind. "
        "The resulting composition achieves better balance between architectural detail and spatial depth, while enhancing the dialogue between classical and modern elements."
    ),
    (
        "Widen the frame to include the woman's full upper body, which is currently cut off, and to reveal more of the surrounding tree and sky. "
        "This adjustment restores the human subject as a complete visual anchor and enhances the sense of interaction with the ducks. "
        "The added context from the tree canopy and open space improves spatial balance and guides the viewer's eye along the curve of the shoreline. "
        "The result is a more harmonious composition that captures both human presence and the calm atmosphere of the lakeside setting."
    ),
]


def get_shift_prompt():
    base_prompt = (
        "The first image is an original image. "
        "The second image is {word_1} version of it, showing improved composition and aesthetics. "
        "Write a paragraph describing how to {word_2_1} the framing of the original image to enhance the composition. "
        "Provide specific and detailed reasons for the {word_2_2}. "
        "Assume only the original image is given. "
        "Do NOT refer to \"first\" or \"second\" image. "
        "Do NOT describe the camera shift, like \"move the camera to ...\". "
        "Directly describe the results and targets, like \"Place the subject in ..., remove the ... distractions\". "
        "Keep the paragraph concise and under 100 words."
    )
    candidates_1 = ["an adjusted", "a reframed", "a shifted"]
    idx_1 = random.choice(range(len(candidates_1)))
    candidates_2_1 = ["change", "adjust", "modify", "shift"]
    candidates_2_2 = ["change", "adjustment", "modification", "shift"]
    idx_2 = random.choice(range(len(candidates_2_2)))

    base_prompt = base_prompt.format(
        word_1=candidates_1[idx_1], 
        word_2_1=candidates_2_1[idx_2], 
        word_2_2=candidates_2_2[idx_2], 
    )
    examples_select = random.sample(shift_examples, 2)
    prompt = base_prompt + "\n\n" + "Two examples are given for reference:\n" + "\n".join(examples_select)

    return prompt


viewchange_examples = [
    (
        "Change the viewpoint to capture the floral arrangement and backdrop more frontally, reducing perspective distortion and showing the curved elements symmetrically. "
        "Include the entire decorative arch and moon shape to create a balanced frame, while cropping out distracting hallway space to focus attention on the wedding decor. "
        "Adjust the camera height to align with the center of the arrangement, emphasizing depth and layers of flowers for a more immersive and harmonious composition."
    ),
    (
        "Reposition the viewpoint to capture more of the building and surrounding landscape for context. "
        "Align the frame to include the curved driveway as a leading line guiding the eye toward the building. "
        "Reduce the dominance of the foreground pavement by raising the viewpoint, and incorporate more sky to create balance and openness. "
        "This adjustment highlights the symmetry of the architecture and adds depth, making the overall scene appear more spacious and visually inviting."
    ),
    (
        "Adopt a head-on view down the corridor: center the terminal arch and align the columns and hanging lamps symmetrically on both sides. "
        "Exclude the bright courtyard and sky, keeping the shaded walkway and textured walls. "
        "Let repeating columns and crescent shadows dominate the frame and converge to a single vanishing point. "
        "Maintain straight verticals and consistent ceiling lines. "
        "This view maximizes depth, strengthens rhythm and leading lines, reduces distractions, and showcases the architecture's geometric harmony."
    )
]


def get_viewchange_prompt():
    base_prompt = (
        "The first image is an original image. "
        "The second image is {word_1} version of it, showing improved composition and aesthetics. "
        "Write a paragraph describing how to {word_2_1} of the original image to enhance the composition. "
        "Provide specific and detailed reasons for the {word_2_2}. "
        "Assume only the original image is given. "
        "Do NOT refer to \"first\" or \"second\" image. "
        "Do NOT describe the camera shift, like \"move the camera to ...\". "
        "Directly describe the results and targets, like \"Place the subject in ..., remove the ... distractions\". "
        "Keep the paragraph concise and under 100 words."
    )
    candidates_1 = ["a view-changed", "a viewpoint-changed"]
    idx_1 = random.choice(range(len(candidates_1)))
    candidates_2_1 = ["change the view", "change the viewpoint", "adjust the viewpoint"]
    candidates_2_2 = ["change", "change", "adjustment"]
    idx_2 = random.choice(range(len(candidates_2_2)))

    base_prompt = base_prompt.format(
        word_1=candidates_1[idx_1], 
        word_2_1=candidates_2_1[idx_2], 
        word_2_2=candidates_2_2[idx_2], 
    )
    examples_select = random.sample(viewchange_examples, 2)
    prompt = base_prompt + "\n\n" + "Two examples are given for reference:\n" + "\n".join(examples_select)

    return prompt


viewchange_reverse_examples = [
    (
        "Move the camera closer to the ground, allowing empty pavement to dominate the frame and pushing the gate higher in the view. "
        "Shift off-center so the pillars lose balance, and reduce the roller coaster's visibility. "
        "This weakens depth and symmetry, leaving the scene flat and less engaging."
    ),
    (
        "Angle the camera from the side to create distortion and reduce symmetry. "
        "Include hallway space and reflections that distract from the décor. "
        "Lower the viewpoint so floral layers and curved structures are partly hidden, making the arrangement cluttered and unfocused."
    ),
    (
        "Position the view too close to the foreground pavement, letting cracked concrete overwhelm the composition. "
        "Crop the building smaller within the frame, diminishing its presence. "
        "Exclude much of the sky and surrounding trees, reducing spaciousness and balance, which makes the image feel heavy and uninviting."
    )
]


def get_viewchange_reverse_prompt():
    base_prompt = (
        "The first image is an original image. "
        "The second image is {word_1} version of it, showing worsened composition and aesthetics. "
        "Write a paragraph describing how to {word_2_1} of the original image to degrade the composition. "
        "Provide specific and detailed reasons for the {word_2_2}. "
        "Assume only the original image is given. "
        "Do NOT refer to \"first\" or \"second\" image. "
        "Do NOT describe the camera shift, like \"move the camera to ...\". "
        "Directly describe the results and targets, like \"Place the subject in ...\". "
        "Keep the paragraph concise and under 100 words."
    )
    candidates_1 = ["a view-changed", "a viewpoint-changed"]
    idx_1 = random.choice(range(len(candidates_1)))
    candidates_2_1 = ["change the view", "change the viewpoint", "adjust the viewpoint"]
    candidates_2_2 = ["change", "change", "adjustment"]
    idx_2 = random.choice(range(len(candidates_2_2)))

    base_prompt = base_prompt.format(
        word_1=candidates_1[idx_1], 
        word_2_1=candidates_2_1[idx_2], 
        word_2_2=candidates_2_2[idx_2], 
    )
    examples_select = random.sample(viewchange_reverse_examples, 2)
    prompt = base_prompt + "\n\n" + "Two examples are given for reference:\n" + "\n".join(examples_select)

    return prompt


def get_good_prompt():
    base_prompt = (
        "The user wants to enhance the composition of the image. "
        "However, the image is good enough, so there is no need to change anything. "
        "Write a paragraph to respond to the user's request. "
        "Provide specific and detailed reasons for why do you think no change is needed. "
        "Keep the paragraph concise and under 100 words."
    )
    return base_prompt
