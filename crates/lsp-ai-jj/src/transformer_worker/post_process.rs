use super::*;

pub(super) fn post_process_start(response: String, front: &str) -> String {
  let response_chars: Vec<char> = response.chars().collect();
  let front_chars: Vec<char> = front.chars().collect();

  let mut front_match = response_chars.len();
  loop {
    if response_chars.is_empty()
      || front_chars.ends_with(&response_chars[..front_match])
    {
      break;
    } else {
      front_match = front_match.saturating_sub(1);
    }
  }

  if front_match > 0 {
    response_chars[front_match..].iter().collect()
  } else {
    response
  }
}

pub(super) fn post_process_end(response: String, back: &str) -> String {
  let response_chars: Vec<char> = response.chars().collect();
  let back_chars: Vec<char> = back.chars().collect();

  let mut back_match = 0;
  loop {
    if back_match == response_chars.len()
      || back_chars.starts_with(&response_chars[back_match..])
    {
      break;
    } else {
      back_match += 1;
    }
  }

  if back_match > 0 {
    response_chars[..back_match].iter().collect()
  } else {
    response
  }
}

// Some basic post processing that will clean up duplicate characters at the front and back
pub(super) fn post_process_response(
  response: String,
  prompt: &Prompt,
  config: &config::PostProcess,
) -> String {
  match prompt {
    Prompt::ContextAndCode(context_and_code) => {
      // First we need to extract
      let response = if let Some(extractor) = &config.extractor {
        let mut re_map = RE.lock();
        let re = match re_map.get(extractor) {
          Some(re) => re,
          None => {
            let re = Regex::new(extractor).unwrap();
            re_map.insert(extractor.to_owned(), re);
            re_map.get(extractor).unwrap()
          }
        };
        let response = re
          .captures(&response)
          .and_then(|cap| cap.get(1))
          .map(|m| m.as_str().to_string())
          .unwrap_or_default();
        info!("response text after extracting:\n{}", response);
        response
      } else {
        response
      };
      if context_and_code.code.contains("<CURSOR>") {
        let mut split = context_and_code.code.split("<CURSOR>");
        let response = if config.remove_duplicate_start {
          post_process_start(response, split.next().unwrap())
        } else {
          response
        };
        if config.remove_duplicate_end {
          post_process_end(response, split.next().unwrap())
        } else {
          response
        }
      } else if config.remove_duplicate_start {
        post_process_start(response, &context_and_code.code)
      } else {
        response
      }
    }
    Prompt::FIM(fim) => {
      let response = if config.remove_duplicate_start {
        post_process_start(response, &fim.prompt)
      } else {
        response
      };
      if config.remove_duplicate_end {
        post_process_end(response, &fim.suffix)
      } else {
        response
      }
    }
  }
}

